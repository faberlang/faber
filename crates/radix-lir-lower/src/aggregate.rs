//! Physical aggregate construction, typed place projections, overlap-safe copies,
//! and neutral `faber-rt-v1` runtime-backed array operations.

use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, RuntimeArrayInfo, ValueRepr,
    classify_enum_unboxed_applied, classify_struct_unboxed_applied, peel_aliases,
    resolve_nominal_field_ty, resolve_variant_field_ty,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, refuse};
use radix_lir::{
    BitOp, Block, Constant, ConvertOp, Inst, IntBinOp, MemFlags, Op, SlotId, Ty, ValId,
};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirConstant,
    MirOperand, MirPlace, MirPlaceBase, MirProjection, MirStatementKind, MirTerminatorKind,
    MirValueId, MirValueKind,
};
use std::collections::HashSet;

/// Per-local or per-temporary storage allocation in a lowered function.
#[derive(Debug, Clone)]
pub(crate) enum LocalStorage {
    Void,
    Nil,
    Scalar {
        slot: SlotId,
        info: ScalarInfo,
    },
    Physical {
        slot: SlotId,
        layout: PhysicalLayout,
    },
    RuntimeArray {
        slot: SlotId,
        info: RuntimeArrayInfo,
    },
    Handle {
        slot: SlotId,
        kind: HandleKind,
    },
}

/// Aliasing provenance of a physical aggregate address.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PhysicalOrigin {
    /// Address derived from a MIR local or temporary place.
    Place(MirPlaceBase),
    /// Address of a freshly allocated local stack slot never bound to a `MirPlaceBase`.
    FreshSlot(SlotId),
    /// Caller-allocated out-parameter slot (`ret_out_ptr` or `err_ptr`), disjoint from
    /// every callee `Place(_)` and `FreshSlot(_)`.
    OutParam,
    /// Opaque or potentially aliasing address (always staged before copying).
    Unknown,
}

impl PhysicalOrigin {
    pub(crate) fn is_disjoint_from(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Place(d), Self::Place(s)) => d != s,
            (Self::FreshSlot(a), Self::FreshSlot(b)) => a != b,
            (Self::FreshSlot(_), Self::Place(_)) | (Self::Place(_), Self::FreshSlot(_)) => true,
            (Self::OutParam, Self::Place(_) | Self::FreshSlot(_))
            | (Self::Place(_) | Self::FreshSlot(_), Self::OutParam) => true,
            (Self::OutParam, Self::OutParam) | (Self::Unknown, _) | (_, Self::Unknown) => false,
        }
    }

    pub(crate) fn as_place(&self) -> Option<&MirPlaceBase> {
        match self {
            Self::Place(base) => Some(base),
            Self::FreshSlot(_) | Self::OutParam | Self::Unknown => None,
        }
    }
}

/// Lowered representation of an evaluated MIR operand or value.
#[derive(Debug, Clone)]
pub(crate) enum LoweredValue {
    Void,
    Nil,
    Scalar(ValId, ScalarInfo),
    Physical {
        addr: ValId,
        layout: PhysicalLayout,
        base_place: PhysicalOrigin,
    },
    RuntimeArray {
        handle: ValId,
        info: RuntimeArrayInfo,
    },
    Handle {
        ptr: ValId,
        kind: HandleKind,
    },
}

/// Typed target produced by walking a [`MirPlace`] and its projections.
#[derive(Debug, Clone)]
pub(crate) enum ResolvedPlace {
    Void,
    Nil,
    Scalar {
        addr: ValId,
        offset: i32,
        info: ScalarInfo,
    },
    Physical {
        addr: ValId,
        layout: PhysicalLayout,
        base: MirPlaceBase,
    },
    RuntimeArraySlot {
        addr: ValId,
        offset: i32,
        info: RuntimeArrayInfo,
    },
    TensorElement(crate::tensor::TensorPlace),
    RuntimeArrayElem {
        handle: ValId,
        index: ValId,
        info: RuntimeArrayInfo,
    },
    MapEntry {
        map_ptr: ValId,
        key_i64: ValId,
        val_repr: Box<ValueRepr>,
    },
    HandleSlot {
        addr: ValId,
        offset: i32,
        kind: HandleKind,
    },
    Computed(LoweredValue),
}

/// Collect every `MirValueId` referenced via `MirOperand::Value` inside `block`.
///
/// Aggregate-valued `MirValueId`s referenced later in the same block are snapshotted
/// into a fresh temporary slot so subsequent mutations to their source place cannot
/// invalidate the recorded value.
pub(crate) fn collect_referenced_value_ids(block: &MirBlock) -> HashSet<MirValueId> {
    let mut ids = HashSet::new();
    for stmt in &block.statements {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                collect_place_val_ids(place, &mut ids);
                match &value.kind {
                    MirValueKind::Operand(op) => collect_operand_val_ids(op, &mut ids),
                    MirValueKind::Unary { operand, .. } => {
                        collect_operand_val_ids(operand, &mut ids);
                    }
                    MirValueKind::Binary { lhs, rhs, .. } => {
                        collect_operand_val_ids(lhs, &mut ids);
                        collect_operand_val_ids(rhs, &mut ids);
                    }
                    MirValueKind::Closure(c) => collect_operand_val_ids(&c.environment, &mut ids),
                    MirValueKind::Option(opt) => match opt {
                        radix_mir_core::MirOptionOp::None => {}
                        radix_mir_core::MirOptionOp::Some(op)
                        | radix_mir_core::MirOptionOp::IsNil(op)
                        | radix_mir_core::MirOptionOp::IsNotNil(op)
                        | radix_mir_core::MirOptionOp::Unwrap { value: op, .. } => {
                            collect_operand_val_ids(op, &mut ids);
                        }
                        radix_mir_core::MirOptionOp::Coalesce { value, fallback } => {
                            collect_operand_val_ids(value, &mut ids);
                            collect_operand_val_ids(fallback, &mut ids);
                        }
                        radix_mir_core::MirOptionOp::Chain { base, .. } => {
                            collect_operand_val_ids(base, &mut ids);
                        }
                    },
                    MirValueKind::TensorExtent { tensor, .. } => {
                        collect_operand_val_ids(tensor, &mut ids);
                    }
                }
            }
            MirStatementKind::Call {
                destination, args, ..
            } => {
                if let Some(place) = destination {
                    collect_place_val_ids(place, &mut ids);
                }
                for arg in args {
                    collect_operand_val_ids(arg, &mut ids);
                }
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(place) = destination {
                    collect_place_val_ids(place, &mut ids);
                }
                for arg in &call.args {
                    collect_operand_val_ids(arg, &mut ids);
                }
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                collect_place_val_ids(destination, &mut ids);
                match &aggregate.fields {
                    MirAggregateFields::Ordered(items) => {
                        for item in items {
                            match item {
                                MirAggregateItem::Operand(op) | MirAggregateItem::Spread(op) => {
                                    collect_operand_val_ids(op, &mut ids);
                                }
                            }
                        }
                    }
                    MirAggregateFields::Named(fields) => {
                        for f in fields {
                            collect_operand_val_ids(&f.value, &mut ids);
                        }
                    }
                    MirAggregateFields::Keyed(entries) => {
                        for e in entries {
                            collect_operand_val_ids(&e.key, &mut ids);
                            collect_operand_val_ids(&e.value, &mut ids);
                        }
                    }
                }
            }
        }
    }
    match &block.terminator.kind {
        MirTerminatorKind::Return(Some(op)) | MirTerminatorKind::ReturnError(op) => {
            collect_operand_val_ids(op, &mut ids);
        }
        MirTerminatorKind::TryCall {
            destination,
            args,
            error_place,
            ..
        } => {
            if let Some(place) = destination {
                collect_place_val_ids(place, &mut ids);
            }
            collect_place_val_ids(error_place, &mut ids);
            for arg in args {
                collect_operand_val_ids(arg, &mut ids);
            }
        }
        MirTerminatorKind::Branch { condition, .. } => {
            collect_operand_val_ids(condition, &mut ids);
        }
        MirTerminatorKind::Switch { value, .. } => {
            collect_operand_val_ids(value, &mut ids);
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
    ids
}

fn collect_operand_val_ids(op: &MirOperand, out: &mut HashSet<MirValueId>) {
    match op {
        MirOperand::Value(id) => {
            out.insert(*id);
        }
        MirOperand::Place(place) => collect_place_val_ids(place, out),
        MirOperand::Temp(_) | MirOperand::Constant(_) => {}
    }
}

fn collect_place_val_ids(place: &MirPlace, out: &mut HashSet<MirValueId>) {
    for proj in &place.projections {
        if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) = proj {
            collect_operand_val_ids(op, out);
        }
    }
}

pub(crate) fn operand_uses_base(op: &MirOperand, base: &MirPlaceBase) -> bool {
    match op {
        MirOperand::Place(p) => {
            &p.base == base
                || p.projections.iter().any(|proj| match proj {
                    MirProjection::Index(idx) | MirProjection::ProvenIndex(idx) => {
                        operand_uses_base(idx, base)
                    }
                    _ => false,
                })
        }
        MirOperand::Temp(id) => *base == MirPlaceBase::Temp(*id),
        MirOperand::Value(_) | MirOperand::Constant(_) => false,
    }
}

pub(crate) fn fields_use_base(fields: &MirAggregateFields, base: &MirPlaceBase) -> bool {
    match fields {
        MirAggregateFields::Ordered(items) => items.iter().any(|item| match item {
            MirAggregateItem::Operand(op) | MirAggregateItem::Spread(op) => {
                operand_uses_base(op, base)
            }
        }),
        MirAggregateFields::Named(named) => named.iter().any(|f| operand_uses_base(&f.value, base)),
        MirAggregateFields::Keyed(entries) => entries
            .iter()
            .any(|e| operand_uses_base(&e.key, base) || operand_uses_base(&e.value, base)),
    }
}

impl FnLowerer<'_> {
    pub(crate) fn base_storage(&self, base: &MirPlaceBase) -> Result<&LocalStorage, LowerError> {
        match base {
            MirPlaceBase::Local(id) => self
                .local_storage
                .get(id)
                .ok_or(LowerError::UnknownLocal(*id)),
            MirPlaceBase::Temp(id) => self
                .temp_storage
                .get(id)
                .ok_or(LowerError::UnknownTemp(*id)),
        }
    }

    pub(crate) fn emit_stack_addr(&mut self, insts: &mut Vec<Inst>, slot: SlotId) -> ValId {
        let addr = self.alloc_val();
        insts.push(Inst {
            results: vec![(addr, Ty::Ptr)],
            op: Op::StackAddr(slot),
        });
        addr
    }

    pub(crate) fn emit_ptr_offset(
        &mut self,
        insts: &mut Vec<Inst>,
        base: ValId,
        offset: u32,
    ) -> ValId {
        if offset == 0 {
            return base;
        }
        let off_val = self.emit_const(insts, Constant::I64(i64::from(offset)));
        let addr = self.alloc_val();
        insts.push(Inst {
            results: vec![(addr, Ty::Ptr)],
            op: Op::PtrAdd {
                base,
                offset: off_val,
            },
        });
        addr
    }

    pub(crate) fn emit_mem_copy(
        &mut self,
        insts: &mut Vec<Inst>,
        dst: ValId,
        src: ValId,
        size: u32,
    ) {
        if size == 0 {
            return;
        }
        let len = self.emit_const(insts, Constant::I64(i64::from(size)));
        insts.push(Inst {
            results: vec![],
            op: Op::MemCopy { dst, src, len },
        });
    }

    /// Copy a physical aggregate value, staging through a temporary stack slot whenever
    /// source and destination may overlap (never assuming `memcpy` has `memmove` semantics).
    pub(crate) fn copy_physical(
        &mut self,
        insts: &mut Vec<Inst>,
        dst_addr: ValId,
        dst_base: &PhysicalOrigin,
        src_addr: ValId,
        src_base: &PhysicalOrigin,
        layout: &PhysicalLayout,
    ) {
        if layout.size == 0 {
            return;
        }
        if dst_base.is_disjoint_from(src_base) {
            self.emit_mem_copy(insts, dst_addr, src_addr, layout.size);
        } else {
            let tmp_slot = self.alloc_layout_slot(layout.size, layout.align);
            let tmp_addr = self.emit_stack_addr(insts, tmp_slot);
            self.emit_mem_copy(insts, tmp_addr, src_addr, layout.size);
            self.emit_mem_copy(insts, dst_addr, tmp_addr, layout.size);
        }
    }

    /// Snapshot an aggregate value into a fresh temporary stack slot and return its
    /// address and provenance so later copies skip redundant staging.
    pub(crate) fn snapshot_physical_val(
        &mut self,
        insts: &mut Vec<Inst>,
        src_addr: ValId,
        layout: &PhysicalLayout,
    ) -> (ValId, PhysicalOrigin) {
        if layout.size == 0 {
            return (src_addr, PhysicalOrigin::Unknown);
        }
        let tmp_slot = self.alloc_layout_slot(layout.size, layout.align);
        let tmp_addr = self.emit_stack_addr(insts, tmp_slot);
        self.emit_mem_copy(insts, tmp_addr, src_addr, layout.size);
        (tmp_addr, PhysicalOrigin::FreshSlot(tmp_slot))
    }

    /// Snapshot an aggregate value into a fresh temporary stack slot so later mutations
    /// to the source place cannot alter the value.
    pub(crate) fn snapshot_physical(
        &mut self,
        insts: &mut Vec<Inst>,
        src_addr: ValId,
        layout: &PhysicalLayout,
    ) -> ValId {
        self.snapshot_physical_val(insts, src_addr, layout).0
    }

    fn resolve_map_value_repr(
        &self,
        place: &MirPlace,
        map_proj_idx: usize,
    ) -> Result<ValueRepr, LowerError> {
        let mut cur = match place.base {
            MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
            MirPlaceBase::Temp(id) => self.temp_tys.get(&id).copied(),
        };
        for proj in &place.projections[..map_proj_idx] {
            let Some(ty_id) = cur.and_then(|t| crate::layout::peel_aliases(self.mir_ctx, t)) else {
                cur = None;
                break;
            };
            cur = match (proj, self.types.get(ty_id)) {
                (
                    MirProjection::Field(sym),
                    radix_types::Type::Struct(_)
                    | radix_types::Type::Enum(_)
                    | radix_types::Type::Applied(..),
                ) => resolve_nominal_field_ty(self.mir_ctx, ty_id, *sym, &self.name)
                    .ok()
                    .flatten(),
                (MirProjection::Field(sym), radix_types::Type::Record(fields)) => {
                    fields.get(sym).copied()
                }
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    radix_types::Type::Array(elem)
                    | radix_types::Type::RangedArray { element: elem, .. },
                ) => Some(*elem),
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    radix_types::Type::BoundedArray { element, .. },
                ) => Some(*element),
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    radix_types::Type::Map(_, val_ty) | radix_types::Type::Ledger(_, val_ty),
                ) => Some(*val_ty),
                (
                    MirProjection::VariantField { variant, field },
                    radix_types::Type::Enum(_) | radix_types::Type::Applied(..),
                ) => resolve_variant_field_ty(self.mir_ctx, ty_id, *variant, *field, &self.name)
                    .ok()
                    .flatten(),
                _ => None,
            };
        }
        let Some(map_ty) = cur.and_then(|t| crate::layout::peel_aliases(self.mir_ctx, t)) else {
            return Err(refuse("place-projection-map-type", &self.name));
        };
        let (radix_types::Type::Map(_, val_ty) | radix_types::Type::Ledger(_, val_ty)) =
            self.types.get(map_ty)
        else {
            return Err(refuse("place-projection-map-type", &self.name));
        };
        crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            radix_mir_core::MirType::semantic(*val_ty),
            &self.name,
            self.channel_handles,
        )
    }

    /// Resolve a [`MirPlace`] by walking its projections in MIR order.
    pub(crate) fn resolve_place_typed(
        &mut self,
        place: &MirPlace,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ResolvedPlace, LowerError> {
        let storage = self.base_storage(&place.base)?.clone();
        let direct_phys = matches!(storage, LocalStorage::Physical { .. });
        let (mut addr, mut current_repr) = match storage {
            LocalStorage::Void => {
                if !place.projections.is_empty() {
                    return Err(refuse("place-projection-void", &self.name));
                }
                return Ok(ResolvedPlace::Void);
            }
            LocalStorage::Nil => {
                if !place.projections.is_empty() {
                    return Err(refuse("place-projection-nil", &self.name));
                }
                return Ok(ResolvedPlace::Nil);
            }
            LocalStorage::Scalar { slot, info } => {
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                (addr, ValueRepr::Scalar(info))
            }
            LocalStorage::Physical { slot, layout } => {
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                (addr, ValueRepr::Physical(layout))
            }
            LocalStorage::RuntimeArray { slot, info } => {
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                (addr, ValueRepr::RuntimeArray(info))
            }
            LocalStorage::Handle { slot, kind } => {
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                (addr, ValueRepr::Handle(kind))
            }
        };

        let mut static_offset: u32 = 0;
        let mut capture_content_ty: Option<radix_types::TypeId> = None;
        let mut current_ty: Option<radix_types::TypeId> = match place.base {
            MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
            MirPlaceBase::Temp(id) => self.temp_tys.get(&id).copied(),
        };

        for (proj_idx, proj) in place.projections.iter().enumerate() {
            let is_last = proj_idx + 1 == place.projections.len();
            if let ValueRepr::Handle(
                kind @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)),
            ) = current_repr
            {
                let applied_unboxed = if let Some(raw_ty) = current_ty
                    && let Some(peeled) = peel_aliases(self.mir_ctx, raw_ty)
                    && let radix_types::Type::Applied(_, args) = self.types.get(peeled)
                {
                    let (ptr_addr, load_off) = match i32::try_from(static_offset) {
                        Ok(off) => (addr, off),
                        Err(_) => (
                            self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                            0,
                        ),
                    };
                    let box_ptr = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(box_ptr, Ty::Ptr)],
                        op: Op::Load {
                            addr: ptr_addr,
                            offset: load_off,
                            ty: Ty::Ptr,
                            flags: MemFlags::natural(),
                        },
                    });
                    let unboxed = match kind {
                        HandleKind::BoxedStruct(def) => classify_struct_unboxed_applied(
                            self.mir_ctx,
                            peeled,
                            def,
                            args,
                            &self.name,
                            self.channel_handles,
                        )?,
                        HandleKind::BoxedEnum(def) => classify_enum_unboxed_applied(
                            self.mir_ctx,
                            peeled,
                            def,
                            args,
                            &self.name,
                            self.channel_handles,
                        )?,
                        _ => return Err(refuse("place-projection-non-boxed", &self.name)),
                    };
                    Some((box_ptr, unboxed))
                } else {
                    None
                };
                let (box_ptr, unboxed) = match applied_unboxed {
                    Some(pair) => pair,
                    None => {
                        self.deref_boxed_nominal(addr, static_offset, kind, &mut cursor.insts)?
                    }
                };
                addr = box_ptr;
                static_offset = 0;
                current_repr = unboxed;
            }
            let pre_proj_ty = current_ty;
            let next_ty = current_ty
                .and_then(|raw| peel_aliases(self.mir_ctx, raw))
                .and_then(|peeled| match proj {
                    MirProjection::Field(sym) => match self.types.get(peeled) {
                        radix_types::Type::Record(fields) => fields.get(sym).copied(),
                        radix_types::Type::Point(space) => self
                            .types
                            .resolve_space_ref_domain_readonly(space)
                            .ok()
                            .flatten()
                            .and_then(|domain| {
                                domain
                                    .axes
                                    .iter()
                                    .find(|axis| axis.name == *sym)
                                    .map(|axis| axis.ty)
                            }),
                        radix_types::Type::Struct(_)
                        | radix_types::Type::Enum(_)
                        | radix_types::Type::Applied(..) => {
                            resolve_nominal_field_ty(self.mir_ctx, peeled, *sym, &self.name)
                                .ok()
                                .flatten()
                        }
                        _ => None,
                    },
                    MirProjection::VariantField { variant, field } => {
                        resolve_variant_field_ty(self.mir_ctx, peeled, *variant, *field, &self.name)
                            .ok()
                            .flatten()
                    }
                    MirProjection::Index(idx_op) | MirProjection::ProvenIndex(idx_op) => {
                        match self.types.get(peeled) {
                            radix_types::Type::Array(elem)
                            | radix_types::Type::RangedArray { element: elem, .. }
                            | radix_types::Type::BoundedArray { element: elem, .. }
                            | radix_types::Type::Cursor(elem)
                            | radix_types::Type::AsyncCursor(elem, _) => Some(*elem),
                            radix_types::Type::Map(_, val) | radix_types::Type::Ledger(_, val) => {
                                Some(*val)
                            }
                            radix_types::Type::Tensor(elem, _) => Some(*elem),
                            radix_types::Type::Tuple(elems) => match idx_op {
                                MirOperand::Constant(MirConstant::Int(n)) => {
                                    usize::try_from(*n).ok().and_then(|i| elems.get(i).copied())
                                }
                                MirOperand::Constant(MirConstant::UInt(n)) => {
                                    usize::try_from(*n).ok().and_then(|i| elems.get(i).copied())
                                }
                                _ => None,
                            },
                            radix_types::Type::Primitive(radix_types::Primitive::String)
                            | radix_types::Type::BoundedString { .. } => {
                                Some(self.types.primitive(radix_types::Primitive::String))
                            }
                            radix_types::Type::Primitive(radix_types::Primitive::Ascii)
                            | radix_types::Type::BoundedAscii { .. } => {
                                Some(self.types.primitive(radix_types::Primitive::Ascii))
                            }
                            _ => None,
                        }
                    }
                    MirProjection::ClosureCapture {
                        environment,
                        source,
                    } => self
                        .closure_envs
                        .get(environment)
                        .and_then(|e| e.captures.iter().find(|c| c.source == *source))
                        .map(|c| c.ty.semantic_id()),
                    MirProjection::SharedCell => capture_content_ty.or(Some(peeled)),
                    MirProjection::VectorLane(_)
                    | MirProjection::MatrixCell { .. }
                    | MirProjection::ComplexPart(_) => None,
                });
            match proj {
                MirProjection::Field(sym) => {
                    match self.resolve_field_projection(
                        addr,
                        static_offset,
                        current_repr,
                        pre_proj_ty,
                        *sym,
                        is_last,
                        cursor,
                        completed,
                    )? {
                        crate::text_windowing::ProjectedStep::Done(resolved) => {
                            return Ok(resolved);
                        }
                        crate::text_windowing::ProjectedStep::Next {
                            addr: next_addr,
                            repr,
                        } => {
                            addr = next_addr;
                            static_offset = 0;
                            current_repr = repr;
                        }
                    }
                }
                MirProjection::Index(idx_op) | MirProjection::ProvenIndex(idx_op) => {
                    match current_repr {
                        ValueRepr::Physical(PhysicalLayout {
                            kind: AggregateLayoutKind::Tuple(members),
                            ..
                        }) => {
                            let idx = constant_tuple_index(idx_op, members.len(), &self.name)?;
                            let member = members
                                .into_iter()
                                .nth(idx)
                                .ok_or_else(|| refuse("place-projection-tuple-oob", &self.name))?;
                            static_offset =
                                static_offset.checked_add(member.offset).ok_or_else(|| {
                                    refuse("place-projection-offset-overflow", &self.name)
                                })?;
                            current_repr = member.repr;
                        }
                        ValueRepr::Physical(PhysicalLayout {
                            kind:
                                AggregateLayoutKind::BoundedArray {
                                    elem,
                                    elem_stride,
                                    data_offset,
                                    ..
                                },
                            ..
                        }) => {
                            addr = self.emit_ptr_offset(&mut cursor.insts, addr, static_offset);
                            static_offset = 0;
                            let idx_i64 =
                                self.lower_bounded_index_checked(addr, idx_op, cursor, completed)?;
                            let stride_val = self.emit_const(
                                &mut cursor.insts,
                                Constant::I64(i64::from(elem_stride)),
                            );
                            let scaled = self.alloc_val();
                            cursor.insts.push(Inst {
                                results: vec![(scaled, Ty::I64)],
                                op: Op::IntBin {
                                    op: IntBinOp::Mul,
                                    lhs: idx_i64,
                                    rhs: stride_val,
                                },
                            });
                            let base_off = self.emit_const(
                                &mut cursor.insts,
                                Constant::I64(i64::from(data_offset)),
                            );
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
                                    base: addr,
                                    offset: total_off,
                                },
                            });
                            addr = elem_addr;
                            current_repr = *elem;
                        }
                        ValueRepr::RuntimeArray(info) => {
                            match self.resolve_runtime_array_index(
                                addr,
                                static_offset,
                                info,
                                idx_op,
                                is_last,
                                cursor,
                                completed,
                            )? {
                                crate::text_windowing::ProjectedStep::Done(resolved) => {
                                    return Ok(resolved);
                                }
                                crate::text_windowing::ProjectedStep::Next {
                                    addr: next_addr,
                                    repr,
                                } => {
                                    addr = next_addr;
                                    static_offset = 0;
                                    current_repr = repr;
                                }
                            }
                        }
                        ValueRepr::Handle(
                            kind @ (HandleKind::Text | HandleKind::Ascii | HandleKind::Bytes),
                        ) => {
                            let step = if kind == HandleKind::Bytes {
                                self.resolve_bytes_index(
                                    addr,
                                    static_offset,
                                    idx_op,
                                    is_last,
                                    cursor,
                                    completed,
                                )?
                            } else {
                                self.resolve_text_index(
                                    addr,
                                    static_offset,
                                    kind,
                                    idx_op,
                                    is_last,
                                    cursor,
                                    completed,
                                )?
                            };
                            match step {
                                crate::text_windowing::ProjectedStep::Done(resolved) => {
                                    return Ok(resolved);
                                }
                                crate::text_windowing::ProjectedStep::Next {
                                    addr: next_addr,
                                    repr,
                                } => {
                                    addr = next_addr;
                                    static_offset = 0;
                                    current_repr = repr;
                                }
                            }
                        }
                        ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger) => {
                            let load_off = i32::try_from(static_offset).unwrap_or(0);
                            if i32::try_from(static_offset).is_err() {
                                addr = self.emit_ptr_offset(&mut cursor.insts, addr, static_offset);
                            }
                            let map_ptr = self.alloc_val();
                            cursor.insts.push(Inst {
                                results: vec![(map_ptr, Ty::Ptr)],
                                op: Op::Load {
                                    addr,
                                    offset: load_off,
                                    ty: Ty::Ptr,
                                    flags: MemFlags::natural(),
                                },
                            });
                            let (key_i64, map_ptr) = self.encode_map_index_key(
                                map_ptr,
                                pre_proj_ty,
                                idx_op,
                                cursor,
                                completed,
                            )?;
                            let val_repr = self.resolve_map_value_repr(place, proj_idx)?;
                            if is_last {
                                return Ok(ResolvedPlace::MapEntry {
                                    map_ptr,
                                    key_i64,
                                    val_repr: Box::new(val_repr),
                                });
                            }
                            let get_imp = self.imports.map_get();
                            let raw = self.call_rt_import_val(
                                &mut cursor.insts,
                                get_imp,
                                &[map_ptr, key_i64],
                                Ty::I64,
                            );
                            match val_repr {
                                ValueRepr::Physical(layout) => {
                                    addr = self.emit_convert(
                                        &mut cursor.insts,
                                        ConvertOp::Bitcast,
                                        raw,
                                        Ty::Ptr,
                                    );
                                    static_offset = 0;
                                    current_repr = ValueRepr::Physical(layout);
                                }
                                other @ (ValueRepr::Handle(
                                    HandleKind::Map
                                    | HandleKind::Ledger
                                    | HandleKind::BoxedStruct(_)
                                    | HandleKind::BoxedEnum(_),
                                )
                                | ValueRepr::RuntimeArray(_)) => {
                                    let ptr = self.emit_convert(
                                        &mut cursor.insts,
                                        ConvertOp::Bitcast,
                                        raw,
                                        Ty::Ptr,
                                    );
                                    let slot = self.alloc_layout_slot(8, 8);
                                    let slot_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                                    cursor.insts.push(Inst {
                                        results: vec![],
                                        op: Op::Store {
                                            addr: slot_addr,
                                            offset: 0,
                                            val: ptr,
                                            flags: MemFlags::natural(),
                                        },
                                    });
                                    addr = slot_addr;
                                    static_offset = 0;
                                    current_repr = other;
                                }
                                _ => return Err(refuse("place-projection-map-nested", &self.name)),
                            }
                        }
                        ValueRepr::Handle(HandleKind::Tensor) => {
                            return self.resolve_tensor_index_place(
                                addr,
                                static_offset,
                                pre_proj_ty,
                                idx_op,
                                is_last,
                                cursor,
                                completed,
                            );
                        }
                        _ => return Err(refuse("place-projection-index-non-array", &self.name)),
                    }
                }
                MirProjection::VariantField { variant, field } => {
                    let ValueRepr::Physical(PhysicalLayout {
                        kind: AggregateLayoutKind::Enum { variants, .. },
                        ..
                    }) = current_repr
                    else {
                        return Err(refuse("place-projection-variant-field", &self.name));
                    };
                    let (field_offset, field_repr) = self.project_place_variant_field(
                        addr,
                        static_offset,
                        &variants,
                        *variant,
                        *field,
                        direct_phys.then_some((&place.base, proj_idx)),
                        cursor,
                        completed,
                    )?;
                    static_offset = static_offset
                        .checked_add(field_offset)
                        .ok_or_else(|| refuse("place-projection-offset-overflow", &self.name))?;
                    current_repr = field_repr;
                }
                MirProjection::ClosureCapture {
                    environment,
                    source,
                } => {
                    let (env_ptr, field_off, field_repr, content_ty) = self
                        .project_closure_capture(
                            addr,
                            static_offset,
                            &current_repr,
                            *environment,
                            *source,
                            cursor,
                        )?;
                    addr = env_ptr;
                    static_offset = field_off;
                    current_repr = field_repr;
                    capture_content_ty = Some(content_ty);
                }
                MirProjection::SharedCell => {
                    let (cell_ptr, cell_off, content_repr) = self.project_shared_cell(
                        addr,
                        static_offset,
                        &current_repr,
                        &place.base,
                        capture_content_ty,
                        cursor,
                    )?;
                    addr = cell_ptr;
                    static_offset = cell_off;
                    current_repr = content_repr;
                    capture_content_ty = None;
                }
                MirProjection::VectorLane(_) => {
                    return Err(refuse("place-projection-vector-lane", &self.name));
                }
                MirProjection::MatrixCell { .. } => {
                    return Err(refuse("place-projection-matrix-cell", &self.name));
                }
                MirProjection::ComplexPart(_) => {
                    return Err(refuse("place-projection-complex-part", &self.name));
                }
            }
            current_ty = next_ty;
        }

        match current_repr {
            ValueRepr::Void => Ok(ResolvedPlace::Void),
            ValueRepr::Nil => Ok(ResolvedPlace::Nil),
            ValueRepr::Never => Err(refuse("never-place", &self.name)),
            ValueRepr::Scalar(info) => {
                let (addr, offset) = match i32::try_from(static_offset) {
                    Ok(off) => (addr, off),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                        0,
                    ),
                };
                Ok(ResolvedPlace::Scalar { addr, offset, info })
            }
            ValueRepr::Physical(layout) => {
                let addr = self.emit_ptr_offset(&mut cursor.insts, addr, static_offset);
                Ok(ResolvedPlace::Physical {
                    addr,
                    layout,
                    base: place.base.clone(),
                })
            }
            ValueRepr::RuntimeArray(info) => {
                let (addr, offset) = match i32::try_from(static_offset) {
                    Ok(off) => (addr, off),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                        0,
                    ),
                };
                Ok(ResolvedPlace::RuntimeArraySlot { addr, offset, info })
            }
            ValueRepr::Handle(kind) => {
                let (addr, offset) = match i32::try_from(static_offset) {
                    Ok(off) => (addr, off),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                        0,
                    ),
                };
                Ok(ResolvedPlace::HandleSlot { addr, offset, kind })
            }
        }
    }

    /// Load a `BoundedArray` live length at offset `0` and trap `IndexOutOfBounds`.
    fn lower_bounded_index_checked(
        &mut self,
        array_addr: ValId,
        idx_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        self.lower_bounded_index_checked_inner(array_addr, idx_op, cursor, completed)
    }

    /// Read a [`ResolvedPlace`] into a [`LoweredValue`].
    pub(crate) fn read_resolved_place(
        &mut self,
        resolved: ResolvedPlace,
        cursor: &mut BlockCursor,
    ) -> LoweredValue {
        match resolved {
            ResolvedPlace::Void => LoweredValue::Void,
            ResolvedPlace::Nil => LoweredValue::Nil,
            ResolvedPlace::Scalar { addr, offset, info } => {
                let v = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(v, info.ty)],
                    op: Op::Load {
                        addr,
                        offset,
                        ty: info.ty,
                        flags: MemFlags::natural(),
                    },
                });
                LoweredValue::Scalar(v, info)
            }
            ResolvedPlace::Physical { addr, layout, base } => LoweredValue::Physical {
                addr,
                layout,
                base_place: PhysicalOrigin::Place(base),
            },
            ResolvedPlace::RuntimeArraySlot { addr, offset, info } => {
                let handle = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(handle, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                LoweredValue::RuntimeArray { handle, info }
            }
            ResolvedPlace::RuntimeArrayElem {
                handle,
                index,
                info,
            } => {
                let raw = self.emit_array_get(&mut cursor.insts, handle, index);
                self.decode_array_elem_value(&mut cursor.insts, raw, &info.elem)
            }
            ResolvedPlace::MapEntry {
                map_ptr,
                key_i64,
                val_repr,
            } => {
                let get_imp = self.imports.map_get();
                let raw = self.call_rt_import_val(
                    &mut cursor.insts,
                    get_imp,
                    &[map_ptr, key_i64],
                    Ty::I64,
                );
                self.decode_array_elem_value(&mut cursor.insts, raw, &val_repr)
            }
            ResolvedPlace::HandleSlot { addr, offset, kind } => {
                let ptr = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(ptr, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                LoweredValue::Handle { ptr, kind }
            }
            ResolvedPlace::TensorElement(p) => self.read_tensor_element(p, cursor),
            ResolvedPlace::Computed(val) => val,
        }
    }

    /// Write a [`LoweredValue`] into a [`ResolvedPlace`].
    pub(crate) fn write_resolved_place(
        &mut self,
        dest: ResolvedPlace,
        value: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match (dest, value) {
            (ResolvedPlace::Void, LoweredValue::Void) | (ResolvedPlace::Nil, LoweredValue::Nil) => {
                Ok(())
            }
            (ResolvedPlace::Scalar { addr, offset, info }, LoweredValue::Scalar(val, val_info)) => {
                let val = self.finish_scalar_to_dst(cursor, completed, val, val_info, info);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (
                ResolvedPlace::Scalar { addr, offset, info },
                LoweredValue::Physical {
                    addr: src_ptr,
                    layout,
                    ..
                },
            ) if crate::wide::wide_spec(&layout).is_some() && !info.ty.is_float() => {
                let val = self.narrow_wide_to_scalar(src_ptr, info, None, cursor, completed)?;
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (
                ResolvedPlace::Physical {
                    addr: dst_addr,
                    layout: dst_layout,
                    base: dst_base,
                },
                val,
            ) if matches!(dst_layout.kind, AggregateLayoutKind::Option { .. }) => self
                .write_option_into_addr(
                    dst_addr,
                    PhysicalOrigin::Place(dst_base),
                    &dst_layout,
                    val,
                    cursor,
                    completed,
                ),
            (
                ResolvedPlace::Physical {
                    addr: dst_addr,
                    layout: dst_layout,
                    base: dst_base,
                },
                val,
            ) if matches!(dst_layout.kind, AggregateLayoutKind::Union { .. }) => self
                .write_union_into_addr(
                    dst_addr,
                    PhysicalOrigin::Place(dst_base),
                    &dst_layout,
                    val,
                    cursor,
                    completed,
                ),
            (
                dest,
                LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    base_place: src_base,
                },
            ) if matches!(src_layout.kind, AggregateLayoutKind::Union { .. }) => {
                let dst_repr = match &dest {
                    ResolvedPlace::Void => ValueRepr::Void,
                    ResolvedPlace::Nil => ValueRepr::Nil,
                    ResolvedPlace::Scalar { info, .. } => ValueRepr::Scalar(*info),
                    ResolvedPlace::Physical { layout, .. } => ValueRepr::Physical(layout.clone()),
                    ResolvedPlace::RuntimeArraySlot { info, .. } => {
                        ValueRepr::RuntimeArray(info.clone())
                    }
                    ResolvedPlace::RuntimeArrayElem { info, .. } => (*info.elem).clone(),
                    ResolvedPlace::MapEntry { val_repr, .. } => (**val_repr).clone(),
                    ResolvedPlace::TensorElement(p) => (*p.elem_repr).clone(),
                    ResolvedPlace::HandleSlot { kind, .. } => ValueRepr::Handle(*kind),
                    ResolvedPlace::Computed(_) => {
                        return Err(refuse("place-write-repr-mismatch", &self.name));
                    }
                };
                let narrowed = self.extract_union_member(
                    src_addr,
                    src_base,
                    &src_layout,
                    &dst_repr,
                    cursor,
                    completed,
                )?;
                self.write_resolved_place(dest, narrowed, cursor, completed)
            }
            (
                ResolvedPlace::Physical {
                    addr: dst_addr,
                    layout: dst_layout,
                    base: dst_base,
                },
                LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    base_place: src_base,
                },
            ) if crate::wide::wide_spec(&dst_layout).is_none()
                || crate::wide::wide_spec(&dst_layout) == crate::wide::wide_spec(&src_layout) =>
            {
                self.copy_physical(
                    &mut cursor.insts,
                    dst_addr,
                    &PhysicalOrigin::Place(dst_base),
                    src_addr,
                    &src_base,
                    &dst_layout,
                );
                Ok(())
            }
            (
                ResolvedPlace::Physical {
                    addr: dst_addr,
                    layout: dst_layout,
                    base: dst_base,
                },
                val,
            ) if crate::wide::wide_spec(&dst_layout).is_some() => {
                let Some(spec) = crate::wide::wide_spec(&dst_layout) else {
                    return Err(refuse("place-write-repr-mismatch", &self.name));
                };
                let converted = self.coerce_to_wide(val, spec, cursor, completed)?;
                let LoweredValue::Physical {
                    addr: src_addr,
                    base_place: src_base,
                    ..
                } = converted
                else {
                    return Err(refuse("place-write-repr-mismatch", &self.name));
                };
                self.copy_physical(
                    &mut cursor.insts,
                    dst_addr,
                    &PhysicalOrigin::Place(dst_base),
                    src_addr,
                    &src_base,
                    &dst_layout,
                );
                Ok(())
            }
            (
                ResolvedPlace::RuntimeArraySlot { addr, offset, .. },
                LoweredValue::RuntimeArray { handle, .. },
            ) => {
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val: handle,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (
                ResolvedPlace::HandleSlot {
                    addr,
                    offset,
                    kind: HandleKind::Value,
                },
                LoweredValue::Nil,
            ) => {
                let ptr = self.box_to_value(LoweredValue::Nil, &mut cursor.insts)?;
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val: ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (
                ResolvedPlace::Physical {
                    addr: dst_addr,
                    layout: dst_layout,
                    ..
                },
                LoweredValue::Handle { ptr, kind },
            ) if Self::boxed_kind_matches_layout(kind, &dst_layout) => {
                self.unbox_to_physical(ptr, dst_addr, &dst_layout, &mut cursor.insts);
                Ok(())
            }
            (
                ResolvedPlace::HandleSlot { addr, offset, kind },
                LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    ..
                },
            ) if Self::boxed_kind_matches_layout(kind, &src_layout) => {
                let box_ptr = self.box_physical_to_arena(src_addr, &src_layout, &mut cursor.insts);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val: box_ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (
                ResolvedPlace::HandleSlot { addr, offset, kind },
                LoweredValue::Handle {
                    ptr,
                    kind: val_kind,
                },
            ) if kind == val_kind
                || (kind == HandleKind::Text && val_kind == HandleKind::Ascii) =>
            {
                let val = if kind == HandleKind::Text && val_kind == HandleKind::Ascii {
                    let imp = self.imports.text_from_ascii();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr)
                } else {
                    ptr
                };
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (ResolvedPlace::HandleSlot { addr, offset, kind }, val)
                if crate::numerics::is_numeric_handle(kind) =>
            {
                let Some(ptr) = self.try_coerce_to_numeric_handle(&val, kind, &mut cursor.insts)?
                else {
                    return Err(refuse("value-repr-mismatch", &self.name));
                };
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset,
                        val: ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            (
                ResolvedPlace::MapEntry {
                    map_ptr,
                    key_i64,
                    val_repr,
                },
                val,
            ) => {
                let encoded = self.encode_array_elem_value(val, &val_repr, cursor, completed)?;
                let imp = self.imports.map_put();
                self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[map_ptr, key_i64, encoded],
                    Ty::Ptr,
                );
                Ok(())
            }
            (
                ResolvedPlace::RuntimeArrayElem {
                    handle,
                    index,
                    info,
                },
                val,
            ) => {
                let encoded = self.encode_array_elem_value(val, &info.elem, cursor, completed)?;
                self.emit_array_set(&mut cursor.insts, handle, index, encoded);
                Ok(())
            }
            (ResolvedPlace::TensorElement(p), v) => {
                self.write_tensor_element(p, v, cursor, completed)
            }
            _ => Err(refuse("place-write-repr-mismatch", &self.name)),
        }
    }

    /// Lower any [`MirOperand`] (scalar, physical aggregate, runtime array, handle, nil, or void).
    pub(crate) fn lower_typed_operand(
        &mut self,
        op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        expected: Option<&ValueRepr>,
    ) -> Result<LoweredValue, LowerError> {
        match op {
            MirOperand::Place(place) => {
                if let [MirProjection::ComplexPart(part)] = place.projections.as_slice() {
                    let base = MirPlace {
                        base: place.base.clone(),
                        projections: Vec::new(),
                    };
                    let resolved = self.resolve_place_typed(&base, cursor, completed)?;
                    let LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Complex,
                    } = self.read_resolved_place(resolved, cursor)
                    else {
                        return Err(refuse("place-projection-complex-part", &self.name));
                    };
                    return Ok(self.lower_complex_part_read(ptr, *part, cursor));
                }
                if let Some(stepped) = self.try_lower_stepped_element(place, cursor)? {
                    return Ok(stepped);
                }
                let resolved = self.resolve_place_typed(place, cursor, completed)?;
                Ok(self.read_resolved_place(resolved, cursor))
            }
            MirOperand::Temp(id) => {
                let place = MirPlace::temp(*id);
                let resolved = self.resolve_place_typed(&place, cursor, completed)?;
                Ok(self.read_resolved_place(resolved, cursor))
            }
            MirOperand::Value(id) => cursor
                .block_vals
                .get(id)
                .cloned()
                .ok_or(LowerError::UnknownValue(*id)),
            MirOperand::Constant(MirConstant::Unit) => match expected {
                Some(ValueRepr::Void) => Ok(LoweredValue::Void),
                _ => Err(refuse("constant-unit", &self.name)),
            },
            MirOperand::Constant(MirConstant::Nil) => Ok(LoweredValue::Nil),
            MirOperand::Constant(
                c @ (MirConstant::String(_) | MirConstant::Ascii(_) | MirConstant::Bytes(_)),
            ) => self.lower_static_constant(c, &mut cursor.insts),
            MirOperand::Constant(MirConstant::Regex { pattern, flags }) => {
                self.lower_regex_constant(*pattern, *flags, &mut cursor.insts)
            }
            MirOperand::Constant(MirConstant::Function(fn_id)) => {
                self.lower_function_value(*fn_id, cursor)
            }
            MirOperand::Constant(
                c @ (MirConstant::Magnus(_)
                | MirConstant::Decimal { .. }
                | MirConstant::Rational { .. }),
            ) => {
                if let MirConstant::Magnus(_) = c {
                    if let Some(ValueRepr::Physical(layout)) = expected
                        && let Some(spec) = crate::wide::wide_spec(layout)
                    {
                        return self.lower_wide_constant(c, spec, &mut cursor.insts);
                    }
                    if let Some(ValueRepr::Scalar(info)) = expected
                        && !matches!(info.ty, Ty::F32 | Ty::F64)
                    {
                        let (val, actual) =
                            self.lower_constant(c, &mut cursor.insts, Some(*info))?;
                        return Ok(LoweredValue::Scalar(val, actual));
                    }
                }
                self.try_lower_numeric_constant(c, &mut cursor.insts)
                    .ok_or_else(|| refuse("constant-numeric", &self.name))
            }
            MirOperand::Constant(c) => {
                if let Some(ValueRepr::Physical(layout)) = expected
                    && let Some(spec) = crate::wide::wide_spec(layout)
                {
                    return self.lower_wide_constant(c, spec, &mut cursor.insts);
                }
                let scalar_hint = match expected {
                    Some(ValueRepr::Scalar(info)) => Some(*info),
                    Some(ValueRepr::Physical(PhysicalLayout {
                        kind: AggregateLayoutKind::Option { payload, .. },
                        ..
                    })) => match payload.as_ref() {
                        ValueRepr::Scalar(info) => Some(*info),
                        _ => None,
                    },
                    Some(ValueRepr::Physical(PhysicalLayout {
                        kind: AggregateLayoutKind::Union { members, .. },
                        ..
                    })) => Self::scalar_hint_for_union(c, members),
                    _ => None,
                };
                let (v, info) = self.lower_constant(c, &mut cursor.insts, scalar_hint)?;
                Ok(LoweredValue::Scalar(v, info))
            }
        }
    }

    /// Lower a scalar operand (including projected scalar places and runtime-array elements).
    pub(crate) fn lower_scalar_operand(
        &mut self,
        op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        expected: Option<ScalarInfo>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let hint = expected.map(ValueRepr::Scalar);
        match self.lower_typed_operand(op, cursor, completed, hint.as_ref())? {
            LoweredValue::Scalar(v, info) => Ok((v, info)),
            LoweredValue::Physical {
                addr,
                layout,
                base_place,
            } if matches!(layout.kind, AggregateLayoutKind::Union { .. }) => {
                let Some(info) = expected else {
                    return Err(refuse("non-scalar-operand", &self.name));
                };
                let narrowed = self.extract_union_member(
                    addr,
                    base_place,
                    &layout,
                    &ValueRepr::Scalar(info),
                    cursor,
                    completed,
                )?;
                match narrowed {
                    LoweredValue::Scalar(v, v_info) => Ok((v, v_info)),
                    _ => Err(refuse("non-scalar-operand", &self.name)),
                }
            }
            LoweredValue::Physical { addr, layout, .. }
                if crate::wide::wide_spec(&layout).is_some()
                    && expected.is_some_and(|i| !i.ty.is_float()) =>
            {
                let Some(info) = expected else {
                    return Err(refuse("non-scalar-operand", &self.name));
                };
                let v = self.narrow_wide_to_scalar(addr, info, None, cursor, completed)?;
                Ok((v, info))
            }
            LoweredValue::Void => Err(refuse("void-as-scalar-operand", &self.name)),
            LoweredValue::Nil
            | LoweredValue::Physical { .. }
            | LoweredValue::RuntimeArray { .. }
            | LoweredValue::Handle { .. } => Err(refuse("non-scalar-operand", &self.name)),
        }
    }

    /// Lower `MirStatementKind::Construct { destination, aggregate }`.
    pub(crate) fn lower_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match aggregate.kind {
            MirAggregateKind::Tensor => {
                return self.lower_tensor_construct(destination, aggregate, cursor, completed);
            }
            MirAggregateKind::SharedCell => {
                return self.lower_construct_shared_cell(destination, aggregate, cursor, completed);
            }
            MirAggregateKind::ClosureEnvironment(env_id) => {
                return self.lower_construct_closure_env(
                    destination,
                    env_id,
                    aggregate,
                    cursor,
                    completed,
                );
            }
            _ => {}
        }
        let repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            aggregate.ty,
            &self.name,
            self.channel_handles,
        )?;
        match (&aggregate.kind, &aggregate.fields, repr) {
            (
                MirAggregateKind::Struct(def),
                MirAggregateFields::Named(_),
                ValueRepr::Handle(HandleKind::BoxedStruct(hdef)),
            ) if *def == hdef => {
                self.lower_boxed_struct_construct(destination, aggregate, *def, cursor, completed)
            }
            (
                MirAggregateKind::Record | MirAggregateKind::Struct(_),
                MirAggregateFields::Named(named),
                ValueRepr::Physical(layout),
            ) => {
                let dest = self.resolve_place_typed(destination, cursor, completed)?;
                let ResolvedPlace::Physical {
                    addr: dst_addr,
                    base: dst_base,
                    ..
                } = dest
                else {
                    return Err(refuse("aggregate-construct-dest-mismatch", &self.name));
                };
                let fields = match &layout.kind {
                    AggregateLayoutKind::Record(fields)
                    | AggregateLayoutKind::Struct { fields, .. } => fields.clone(),
                    _ => return Err(refuse("aggregate-construct-kind-mismatch", &self.name)),
                };
                let needs_staging = fields_use_base(&aggregate.fields, &dst_base);
                let target_addr = if needs_staging && layout.size > 0 {
                    let slot = self.alloc_layout_slot(layout.size, layout.align);
                    self.emit_stack_addr(&mut cursor.insts, slot)
                } else {
                    dst_addr
                };
                // Evaluate fields strictly in MIR written order and store at resolved offsets.
                for item in named {
                    let Some(field) = fields.iter().find(|f| f.name == item.name) else {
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
                if needs_staging && layout.size > 0 {
                    self.emit_mem_copy(&mut cursor.insts, dst_addr, target_addr, layout.size);
                }
                Ok(())
            }
            (
                MirAggregateKind::Point,
                MirAggregateFields::Ordered(items),
                ValueRepr::Physical(layout),
            ) => {
                let Some(ty_id) = peel_aliases(self.mir_ctx, aggregate.ty.semantic_id()) else {
                    return Err(refuse("recursive-type-alias", &self.name));
                };
                let radix_types::Type::Point(space) = self.types.get(ty_id) else {
                    return Err(refuse("point-type", &self.name));
                };
                let domain = self
                    .types
                    .resolve_space_ref_domain_readonly(space)
                    .map_err(|_| refuse("point-domain", &self.name))?
                    .ok_or_else(|| refuse("point-domain", &self.name))?;
                if items.len() != domain.axes.len() {
                    return Err(refuse("point-arity", &self.name));
                }
                let AggregateLayoutKind::Record(fields) = &layout.kind else {
                    return Err(refuse("point-layout", &self.name));
                };
                let dest = self.resolve_place_typed(destination, cursor, completed)?;
                let ResolvedPlace::Physical {
                    addr: dst_addr,
                    base: dst_base,
                    ..
                } = dest
                else {
                    return Err(refuse("aggregate-construct-dest-mismatch", &self.name));
                };
                let needs_staging = fields_use_base(&aggregate.fields, &dst_base);
                let target_addr = if needs_staging && layout.size > 0 {
                    let slot = self.alloc_layout_slot(layout.size, layout.align);
                    self.emit_stack_addr(&mut cursor.insts, slot)
                } else {
                    dst_addr
                };
                for (item, axis) in items.iter().zip(&domain.axes) {
                    let MirAggregateItem::Operand(op) = item else {
                        return Err(refuse("point-spread", &self.name));
                    };
                    let field = fields
                        .iter()
                        .find(|field| field.name == axis.name)
                        .ok_or_else(|| refuse("point-field", &self.name))?;
                    let value =
                        self.lower_typed_operand(op, cursor, completed, Some(&field.repr))?;
                    self.store_into_offset(
                        target_addr,
                        field.offset,
                        &field.repr,
                        value,
                        cursor,
                        completed,
                    )?;
                }
                if needs_staging && layout.size > 0 {
                    self.emit_mem_copy(&mut cursor.insts, dst_addr, target_addr, layout.size);
                }
                Ok(())
            }
            (
                MirAggregateKind::Tuple,
                MirAggregateFields::Ordered(items),
                ValueRepr::Physical(layout),
            ) => {
                let dest = self.resolve_place_typed(destination, cursor, completed)?;
                let ResolvedPlace::Physical {
                    addr: dst_addr,
                    base: dst_base,
                    ..
                } = dest
                else {
                    return Err(refuse("aggregate-construct-dest-mismatch", &self.name));
                };
                let AggregateLayoutKind::Tuple(members) = &layout.kind else {
                    return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
                };
                let members = members.clone();
                let needs_staging = fields_use_base(&aggregate.fields, &dst_base);
                let target_addr = if needs_staging && layout.size > 0 {
                    let slot = self.alloc_layout_slot(layout.size, layout.align);
                    self.emit_stack_addr(&mut cursor.insts, slot)
                } else {
                    dst_addr
                };
                let mut member_idx = 0usize;
                for item in items {
                    match item {
                        MirAggregateItem::Operand(op) => {
                            let Some(member) = members.get(member_idx) else {
                                return Err(refuse("aggregate-construct-tuple-arity", &self.name));
                            };
                            let val = self.lower_typed_operand(
                                op,
                                cursor,
                                completed,
                                Some(&member.repr),
                            )?;
                            self.store_into_offset(
                                target_addr,
                                member.offset,
                                &member.repr,
                                val,
                                cursor,
                                completed,
                            )?;
                            member_idx += 1;
                        }
                        MirAggregateItem::Spread(op) => {
                            let spread_val =
                                self.lower_typed_operand(op, cursor, completed, None)?;
                            let LoweredValue::Physical {
                                addr: src_addr,
                                layout: src_layout,
                                ..
                            } = spread_val
                            else {
                                return Err(refuse("tuple-spread", &self.name));
                            };
                            let AggregateLayoutKind::Tuple(src_members) = src_layout.kind else {
                                return Err(refuse("tuple-spread", &self.name));
                            };
                            for src_m in src_members {
                                let Some(dst_m) = members.get(member_idx) else {
                                    return Err(refuse(
                                        "aggregate-construct-tuple-arity",
                                        &self.name,
                                    ));
                                };
                                let src_m_addr =
                                    self.emit_ptr_offset(&mut cursor.insts, src_addr, src_m.offset);
                                let val =
                                    self.load_from_addr(&mut cursor.insts, src_m_addr, &src_m.repr);
                                self.store_into_offset(
                                    target_addr,
                                    dst_m.offset,
                                    &dst_m.repr,
                                    val,
                                    cursor,
                                    completed,
                                )?;
                                member_idx += 1;
                            }
                        }
                    }
                }
                if member_idx != members.len() {
                    return Err(refuse("aggregate-construct-tuple-arity", &self.name));
                }
                if needs_staging && layout.size > 0 {
                    self.emit_mem_copy(&mut cursor.insts, dst_addr, target_addr, layout.size);
                }
                Ok(())
            }
            (
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(items),
                ValueRepr::Physical(layout),
            ) => {
                let dest = self.resolve_place_typed(destination, cursor, completed)?;
                let ResolvedPlace::Physical {
                    addr: dst_addr,
                    base: dst_base,
                    ..
                } = dest
                else {
                    return Err(refuse("aggregate-construct-dest-mismatch", &self.name));
                };
                let AggregateLayoutKind::BoundedArray {
                    elem,
                    capacity,
                    elem_stride,
                    data_offset,
                } = &layout.kind
                else {
                    return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
                };
                let elem = (**elem).clone();
                let capacity = *capacity;
                let elem_stride = *elem_stride;
                let data_offset = *data_offset;
                let needs_staging = fields_use_base(&aggregate.fields, &dst_base);
                let target_addr = if needs_staging && layout.size > 0 {
                    let slot = self.alloc_layout_slot(layout.size, layout.align);
                    self.emit_stack_addr(&mut cursor.insts, slot)
                } else {
                    dst_addr
                };
                let has_spread = items
                    .iter()
                    .any(|it| matches!(it, MirAggregateItem::Spread(_)));
                if !has_spread {
                    if items.len() > capacity as usize {
                        return Err(refuse("bounded-array-exceeds-capacity", &self.name));
                    }
                    let len_val = self.emit_const(
                        &mut cursor.insts,
                        Constant::I64(i64::try_from(items.len()).unwrap_or(0)),
                    );
                    cursor.insts.push(Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: target_addr,
                            offset: 0,
                            val: len_val,
                            flags: MemFlags::natural(),
                        },
                    });
                    for (idx, item) in items.iter().enumerate() {
                        let MirAggregateItem::Operand(op) = item else {
                            return Err(refuse("bounded-array-spread", &self.name));
                        };
                        let val = self.lower_typed_operand(op, cursor, completed, Some(&elem))?;
                        let idx_u32 = u32::try_from(idx)
                            .map_err(|_| refuse("aggregate-layout-overflow", &self.name))?;
                        let off = idx_u32
                            .checked_mul(elem_stride)
                            .and_then(|o| o.checked_add(data_offset))
                            .ok_or_else(|| refuse("aggregate-layout-overflow", &self.name))?;
                        self.store_into_offset(target_addr, off, &elem, val, cursor, completed)?;
                    }
                } else {
                    self.lower_bounded_array_with_spread(
                        target_addr,
                        items,
                        &elem,
                        capacity,
                        elem_stride,
                        data_offset,
                        cursor,
                        completed,
                    )?;
                }
                if needs_staging && layout.size > 0 {
                    self.emit_mem_copy(&mut cursor.insts, dst_addr, target_addr, layout.size);
                }
                Ok(())
            }
            (
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(items),
                ValueRepr::RuntimeArray(info),
            ) => {
                let mut handle = self.emit_array_new(&mut cursor.insts, info.value_kind);
                for item in items {
                    match item {
                        MirAggregateItem::Operand(op) => {
                            let val =
                                self.lower_typed_operand(op, cursor, completed, Some(&info.elem))?;
                            let encoded =
                                self.encode_array_elem_value(val, &info.elem, cursor, completed)?;
                            handle = self.emit_array_push(&mut cursor.insts, handle, encoded);
                        }
                        MirAggregateItem::Spread(op) => {
                            handle = self
                                .lower_runtime_array_spread(handle, op, &info, cursor, completed)?;
                        }
                    }
                }
                let dest = self.resolve_place_typed(destination, cursor, completed)?;
                self.write_resolved_place(
                    dest,
                    LoweredValue::RuntimeArray { handle, info },
                    cursor,
                    completed,
                )
            }
            (MirAggregateKind::EnumVariant(variant_def), _, ValueRepr::Physical(layout)) => self
                .lower_enum_variant_construct(
                    destination,
                    aggregate,
                    *variant_def,
                    layout,
                    cursor,
                    completed,
                ),
            (
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(items),
                ValueRepr::Handle(HandleKind::Value),
            ) => self.lower_value_array_construct(destination, items, cursor, completed),
            (MirAggregateKind::Map, fields, ValueRepr::Handle(HandleKind::Value)) => {
                self.lower_value_map_construct(destination, fields, cursor, completed)
            }
            (MirAggregateKind::Map, _, ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger)) => {
                self.lower_map_construct(destination, aggregate, cursor, completed)
            }
            (MirAggregateKind::Set, _, ValueRepr::Handle(HandleKind::Set)) => {
                self.lower_set_construct(destination, aggregate, cursor, completed)
            }
            (MirAggregateKind::Complex, _, ValueRepr::Handle(HandleKind::Complex)) => {
                self.lower_complex_construct(destination, aggregate, cursor, completed)
            }
            (
                MirAggregateKind::Interval { inclusive },
                _,
                ValueRepr::Handle(HandleKind::Interval),
            ) => {
                self.lower_interval_construct(destination, aggregate, *inclusive, cursor, completed)
            }
            (kind, _, _) => Err(refuse(
                crate::tensor::unsupported_construct_feature(kind),
                &self.name,
            )),
        }
    }

    pub(crate) fn emit_store_at(
        &mut self,
        insts: &mut Vec<Inst>,
        base_addr: ValId,
        offset: u32,
        val: ValId,
    ) {
        let (addr, off) = match i32::try_from(offset) {
            Ok(o) => (base_addr, o),
            Err(_) => (self.emit_ptr_offset(insts, base_addr, offset), 0),
        };
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: off,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store_into_offset(
        &mut self,
        base_addr: ValId,
        offset: u32,
        field_repr: &ValueRepr,
        val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match (field_repr, val) {
            (ValueRepr::Void, LoweredValue::Void) | (ValueRepr::Nil, LoweredValue::Nil) => Ok(()),
            (ValueRepr::Scalar(info), LoweredValue::Scalar(v, v_info)) => {
                let v = self.finish_scalar_to_dst(cursor, completed, v, v_info, *info);
                self.emit_store_at(&mut cursor.insts, base_addr, offset, v);
                Ok(())
            }
            (
                ValueRepr::Scalar(dst_info),
                LoweredValue::Physical {
                    addr: src_ptr,
                    layout,
                    ..
                },
            ) if crate::wide::wide_spec(&layout).is_some() && !dst_info.ty.is_float() => {
                let v = self.narrow_wide_to_scalar(src_ptr, *dst_info, None, cursor, completed)?;
                self.emit_store_at(&mut cursor.insts, base_addr, offset, v);
                Ok(())
            }
            (ValueRepr::Physical(layout), val)
                if matches!(layout.kind, AggregateLayoutKind::Option { .. }) =>
            {
                let dst_addr = self.emit_ptr_offset(&mut cursor.insts, base_addr, offset);
                self.write_option_into_addr(
                    dst_addr,
                    PhysicalOrigin::Unknown,
                    layout,
                    val,
                    cursor,
                    completed,
                )
            }
            (ValueRepr::Physical(layout), val)
                if matches!(layout.kind, AggregateLayoutKind::Union { .. }) =>
            {
                let dst_addr = self.emit_ptr_offset(&mut cursor.insts, base_addr, offset);
                self.write_union_into_addr(
                    dst_addr,
                    PhysicalOrigin::Unknown,
                    layout,
                    val,
                    cursor,
                    completed,
                )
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
                self.store_into_offset(base_addr, offset, dst_repr, narrowed, cursor, completed)
            }
            (
                ValueRepr::Physical(layout),
                LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    ..
                },
            ) if crate::wide::wide_spec(layout).is_none()
                || crate::wide::wide_spec(layout) == crate::wide::wide_spec(&src_layout) =>
            {
                let dst_addr = self.emit_ptr_offset(&mut cursor.insts, base_addr, offset);
                self.emit_mem_copy(&mut cursor.insts, dst_addr, src_addr, layout.size);
                Ok(())
            }
            (ValueRepr::Physical(layout), val) if crate::wide::wide_spec(layout).is_some() => {
                let Some(spec) = crate::wide::wide_spec(layout) else {
                    return Err(refuse("place-write-repr-mismatch", &self.name));
                };
                let converted = self.coerce_to_wide(val, spec, cursor, completed)?;
                let LoweredValue::Physical { addr: src_addr, .. } = converted else {
                    return Err(refuse("place-write-repr-mismatch", &self.name));
                };
                let dst_addr = self.emit_ptr_offset(&mut cursor.insts, base_addr, offset);
                self.emit_mem_copy(&mut cursor.insts, dst_addr, src_addr, layout.size);
                Ok(())
            }
            (ValueRepr::RuntimeArray(_), LoweredValue::RuntimeArray { handle, .. }) => {
                self.emit_store_at(&mut cursor.insts, base_addr, offset, handle);
                Ok(())
            }
            (ValueRepr::Physical(layout), LoweredValue::Handle { ptr, kind })
                if Self::boxed_kind_matches_layout(kind, layout) =>
            {
                let dst_addr = self.emit_ptr_offset(&mut cursor.insts, base_addr, offset);
                self.unbox_to_physical(ptr, dst_addr, layout, &mut cursor.insts);
                Ok(())
            }
            (
                ValueRepr::Handle(kind),
                LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    ..
                },
            ) if Self::boxed_kind_matches_layout(*kind, &src_layout) => {
                let box_ptr = self.box_physical_to_arena(src_addr, &src_layout, &mut cursor.insts);
                self.emit_store_at(&mut cursor.insts, base_addr, offset, box_ptr);
                Ok(())
            }
            (
                ValueRepr::Handle(kind),
                LoweredValue::Handle {
                    ptr,
                    kind: val_kind,
                },
            ) if *kind == val_kind
                || (*kind == HandleKind::Text && val_kind == HandleKind::Ascii) =>
            {
                let val = if *kind == HandleKind::Text && val_kind == HandleKind::Ascii {
                    let imp = self.imports.text_from_ascii();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr)
                } else {
                    ptr
                };
                self.emit_store_at(&mut cursor.insts, base_addr, offset, val);
                Ok(())
            }
            (ValueRepr::Handle(dst_kind), other)
                if crate::numerics::is_numeric_handle(*dst_kind) =>
            {
                let Some(ptr) =
                    self.try_coerce_to_numeric_handle(&other, *dst_kind, &mut cursor.insts)?
                else {
                    return Err(refuse("aggregate-field-repr-mismatch", &self.name));
                };
                let (addr, off) = match i32::try_from(offset) {
                    Ok(o) => (base_addr, o),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, base_addr, offset),
                        0,
                    ),
                };
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset: off,
                        val: ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            _ => Err(refuse("aggregate-field-repr-mismatch", &self.name)),
        }
    }

    pub(crate) fn emit_array_new(&mut self, insts: &mut Vec<Inst>, value_kind: u32) -> ValId {
        let import = self.imports.array_new();
        let kind_i32 = i32::try_from(value_kind).unwrap_or(0);
        let kind_val = self.emit_const(insts, Constant::I32(kind_i32));
        let mut args = Vec::with_capacity(2);
        if let Some(arena) = self.arena_val {
            args.push(arena);
        }
        args.push(kind_val);
        let handle = self.alloc_val();
        insts.push(Inst {
            results: vec![(handle, Ty::Ptr)],
            op: Op::CallImport { import, args },
        });
        handle
    }

    pub(crate) fn emit_array_push(
        &mut self,
        insts: &mut Vec<Inst>,
        handle: ValId,
        val_i64: ValId,
    ) -> ValId {
        let import = self.imports.array_push();
        let mut args = Vec::with_capacity(3);
        if let Some(arena) = self.arena_val {
            args.push(arena);
        }
        args.push(handle);
        args.push(val_i64);
        let next = self.alloc_val();
        insts.push(Inst {
            results: vec![(next, Ty::Ptr)],
            op: Op::CallImport { import, args },
        });
        next
    }

    /// Load the raw 64-bit element word at `idx_i64` from a `faber-rt-v1` array handle.
    ///
    /// Callers MUST ensure `0 <= idx_i64 < len` on the dominating path when
    /// `inline_host_rt` is enabled (native 64-bit host loads
    /// `handle->list->items[idx_i64].bits` directly without a call). When
    /// `inline_host_rt` is `false` (`wasm32` / canonical oracle), emits the
    /// checked `__faber_rt_v1_array_get` import call.
    pub(crate) fn emit_array_get(
        &mut self,
        insts: &mut Vec<Inst>,
        handle: ValId,
        idx_i64: ValId,
    ) -> ValId {
        if !self.inline_host_rt {
            let import = self.imports.array_get();
            let mut args = Vec::with_capacity(3);
            if let Some(arena) = self.arena_val {
                args.push(arena);
            }
            args.push(handle);
            args.push(idx_i64);
            let raw = self.alloc_val();
            insts.push(Inst {
                results: vec![(raw, Ty::I64)],
                op: Op::CallImport { import, args },
            });
            return raw;
        }
        use radix_runtime_contract::clif_shapes::{
            FaberClifListCell, FaberClifListHeader, FaberRtV1ArrayHeader,
        };
        const LIST_CELL_SHIFT: i64 = 4;
        const _: () = {
            assert!(std::mem::size_of::<FaberClifListCell>() == 1usize << LIST_CELL_SHIFT);
            assert!(std::mem::offset_of!(FaberRtV1ArrayHeader, list) <= i32::MAX as usize);
            assert!(std::mem::offset_of!(FaberClifListHeader, items) <= i32::MAX as usize);
            assert!(std::mem::offset_of!(FaberClifListCell, bits) <= i32::MAX as usize);
        };
        let list_ptr = self.alloc_val();
        insts.push(Inst {
            results: vec![(list_ptr, Ty::Ptr)],
            op: Op::Load {
                addr: handle,
                offset: std::mem::offset_of!(FaberRtV1ArrayHeader, list) as i32,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let items = self.alloc_val();
        insts.push(Inst {
            results: vec![(items, Ty::Ptr)],
            op: Op::Load {
                addr: list_ptr,
                offset: std::mem::offset_of!(FaberClifListHeader, items) as i32,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let shift = self.emit_const(insts, Constant::I64(LIST_CELL_SHIFT));
        let byte_off = self.emit_bit(insts, BitOp::Shl, Ty::I64, idx_i64, shift);
        let cell_ptr = self.alloc_val();
        insts.push(Inst {
            results: vec![(cell_ptr, Ty::Ptr)],
            op: Op::PtrAdd {
                base: items,
                offset: byte_off,
            },
        });
        let bits = self.alloc_val();
        insts.push(Inst {
            results: vec![(bits, Ty::I64)],
            op: Op::Load {
                addr: cell_ptr,
                offset: std::mem::offset_of!(FaberClifListCell, bits) as i32,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        bits
    }

    pub(crate) fn emit_array_set(
        &mut self,
        insts: &mut Vec<Inst>,
        handle: ValId,
        idx_i64: ValId,
        val_i64: ValId,
    ) {
        let import = self.imports.array_set();
        let mut args = Vec::with_capacity(4);
        if let Some(arena) = self.arena_val {
            args.push(arena);
        }
        args.push(handle);
        args.push(idx_i64);
        args.push(val_i64);
        insts.push(Inst {
            results: vec![],
            op: Op::CallImport { import, args },
        });
    }

    pub(crate) fn encode_runtime_elem(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        info: ScalarInfo,
    ) -> ValId {
        match info.ty {
            Ty::I64 => val,
            Ty::F64 => self.emit_convert(insts, ConvertOp::Bitcast, val, Ty::I64),
            Ty::F32 => {
                let bits32 = self.emit_convert(insts, ConvertOp::Bitcast, val, Ty::I32);
                self.emit_convert(insts, ConvertOp::ZExt, bits32, Ty::I64)
            }
            _ => self.fit_extend(insts, val, info, Ty::I64),
        }
    }

    pub(crate) fn decode_runtime_elem(
        &mut self,
        insts: &mut Vec<Inst>,
        raw_i64: ValId,
        info: ScalarInfo,
    ) -> ValId {
        match info.ty {
            Ty::I64 => raw_i64,
            Ty::F64 => self.emit_convert(insts, ConvertOp::Bitcast, raw_i64, Ty::F64),
            Ty::F32 => {
                let bits32 = self.emit_convert(insts, ConvertOp::Trunc, raw_i64, Ty::I32);
                self.emit_convert(insts, ConvertOp::Bitcast, bits32, Ty::F32)
            }
            _ => self.emit_convert(insts, ConvertOp::Trunc, raw_i64, info.ty),
        }
    }
}

fn constant_tuple_index(
    idx_op: &MirOperand,
    len: usize,
    context: &str,
) -> Result<usize, LowerError> {
    let idx = match idx_op {
        MirOperand::Constant(MirConstant::Int(n)) => usize::try_from(*n).ok(),
        MirOperand::Constant(MirConstant::UInt(n)) => usize::try_from(*n).ok(),
        _ => return Err(refuse("place-projection-non-const-tuple-index", context)),
    };
    idx.filter(|&i| i < len)
        .ok_or_else(|| refuse("place-projection-tuple-oob", context))
}

#[cfg(test)]
#[path = "aggregate_test.rs"]
mod tests;

#[cfg(test)]
#[path = "copy_physical_test.rs"]
mod copy_physical_test;
