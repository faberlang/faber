//! Boxed nominal struct construction/defaults, memoized graph-preserving `Duplicate`
//! deep copy, and memoized arena promotion for heap-allocated `BoxedStruct` / `BoxedEnum`
//! graphs.
//!
//! All deep-copy and promotion helpers reuse existing `faber-rt-v1` symbols (zero new ABI
//! symbols): `map_new(VALUE_KIND_I64, VALUE_KIND_I64)` / `map_contains` / `map_get` /
//! `map_put` back an `src_ptr_i64 -> dst_ptr_i64` memo table stored through an 8-byte
//! `memo_slot: Ptr` so resized map handles stay visible across recursive calls.

use crate::aggregate::{LoweredValue, PhysicalOrigin};
use crate::layout::{
    AggregateLayoutKind, DataTable, HandleKind, ImportTable, PhysicalLayout, RuntimeArrayInfo,
    ValueRepr, classify_enum_unboxed, classify_enum_unboxed_applied, classify_repr_with_channels,
    classify_struct_unboxed, classify_struct_unboxed_applied, peel_aliases, repr_abi_value_kind,
    resolve_nominal_field_ty, resolve_variant_field_ty,
};
use crate::{BlockCursor, FnLowerer, LowerError, refuse};
use radix_abi::VALUE_KIND_I64;
use radix_hir::DefId;
use radix_lir::{
    Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, FuncId, Function, Inst, IntBinOp,
    MemFlags, Op, Sig, Term, Ty, ValId,
};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirClosureEnvironment, MirClosureEnvironmentId,
    MirFunctionId, MirOperand, MirPlace, MirType, MirValidationContext,
};
use radix_types::{Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

/// Cache key for lazily generated boxed nominal deep-copy and arena-promotion helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DeepCopyKey {
    pub(crate) is_enum: bool,
    pub(crate) def: DefId,
    pub(crate) opt_ty: Option<TypeId>,
    pub(crate) is_promote: bool,
}

/// Queued entry drained after lowering user functions so nested nominal graphs emit
/// their helpers in a fixpoint loop.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeepCopyEntry {
    pub(crate) func_id: FuncId,
    pub(crate) key: DeepCopyKey,
}

#[derive(Clone, Copy)]
enum GraphOp {
    DeepCopy,
    Promote { child: ValId },
}

/// Return `true` when `layout` carries or contains a heap pointer that must be promoted out
/// of a detached child arena before release.
pub(crate) fn physical_needs_arena_promote(layout: &PhysicalLayout) -> bool {
    match &layout.kind {
        AggregateLayoutKind::WideLimbs { .. } => false,
        AggregateLayoutKind::Record(fields) | AggregateLayoutKind::Struct { fields, .. } => fields
            .iter()
            .any(|f| FnLowerer::repr_needs_arena_promote(&f.repr)),
        AggregateLayoutKind::Tuple(members) => members
            .iter()
            .any(|m| FnLowerer::repr_needs_arena_promote(&m.repr)),
        AggregateLayoutKind::BoundedArray { elem, .. } => FnLowerer::repr_needs_arena_promote(elem),
        AggregateLayoutKind::Option { payload, .. } => FnLowerer::repr_needs_arena_promote(payload),
        AggregateLayoutKind::Enum { variants, .. } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| FnLowerer::repr_needs_arena_promote(&f.repr))
        }),
        AggregateLayoutKind::Union { members, .. } => members
            .iter()
            .any(|m| FnLowerer::repr_needs_arena_promote(&m.repr)),
    }
}

/// Return whether a struct field should be classified as `Option<resolved_ty>` due to
/// `nullable_struct_fields`.
pub(crate) fn is_nullable_struct_field(
    ctx: &MirValidationContext<'_>,
    def: DefId,
    sym: radix_lexer::Symbol,
    resolved_ty: TypeId,
) -> bool {
    ctx.nullable_struct_fields
        .get(&def)
        .is_some_and(|s| s.contains(&sym))
        && !peel_aliases(ctx, resolved_ty)
            .is_some_and(|p| matches!(ctx.types.as_table().get(p), Type::Option(_)))
}

/// Compute the physical layout of a nominal struct, honoring a compatible shared MIR layout.
pub(crate) fn build_struct_physical_layout(
    def: DefId,
    shared: Option<&radix_mir_core::MirStructLayout>,
    resolved_fields: Vec<(radix_lexer::Symbol, ValueRepr)>,
    context: &str,
) -> Result<ValueRepr, LowerError> {
    let use_shared = shared.filter(|sl| shared_layout_compatible(sl, &resolved_fields));
    let mut field_layouts = Vec::with_capacity(resolved_fields.len());
    let mut cursor: u32 = 0;
    let mut max_align: u32 = 1;
    for (sym, repr) in resolved_fields {
        let f_align = repr.storage_align();
        let f_size = repr.storage_size();
        let offset = use_shared
            .and_then(|sl| sl.fields.iter().find(|f| f.name == sym).map(|f| f.offset))
            .unwrap_or_else(|| {
                let mask = f_align.max(1) - 1;
                cursor.checked_add(mask).map_or(u32::MAX, |v| v & !mask)
            });
        if offset == u32::MAX {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        let end = offset
            .checked_add(f_size)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if end > crate::layout::MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        cursor = cursor.max(end);
        max_align = max_align.max(f_align);
        field_layouts.push(crate::layout::FieldLayout {
            name: sym,
            offset,
            repr,
        });
    }
    let (size, align) = if let Some(sl) = use_shared {
        (sl.size, sl.align.max(1))
    } else {
        let mask = max_align.max(1) - 1;
        let padded = cursor
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if padded > crate::layout::MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        (padded, max_align)
    };
    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::Struct {
            def,
            fields: field_layouts,
        },
    }))
}

/// Compute `shared_layout_compatible` for a nominal struct layout.
pub(crate) fn shared_layout_compatible(
    shared: &radix_mir_core::MirStructLayout,
    fields: &[(radix_lexer::Symbol, ValueRepr)],
) -> bool {
    shared.fields.len() == fields.len()
        && shared.fields.iter().zip(fields).all(|(sf, (sym, repr))| {
            sf.name == *sym && sf.size == repr.storage_size() && sf.align == repr.storage_align()
        })
}

/// Return the unboxed [`PhysicalLayout`] for a `BoxedStruct(def)` or `BoxedEnum(def)`,
/// honoring generic `Type::Applied` arguments when `opt_ty` is available.
pub(crate) fn unbox_nominal_for_ty(
    mir_ctx: &MirValidationContext<'_>,
    kind: HandleKind,
    opt_ty: Option<TypeId>,
    context: &str,
    channel_handles: &HashSet<TypeId>,
) -> Result<PhysicalLayout, LowerError> {
    let applied = opt_ty
        .and_then(|t| peel_aliases(mir_ctx, t))
        .and_then(|peeled| match mir_ctx.types.as_table().get(peeled) {
            Type::Applied(_, args) => Some((peeled, args)),
            _ => None,
        });
    let repr = match (kind, applied) {
        (HandleKind::BoxedStruct(def), Some((p, args))) => {
            classify_struct_unboxed_applied(mir_ctx, p, def, args, context, channel_handles)?
        }
        (HandleKind::BoxedStruct(def), None) => {
            classify_struct_unboxed(mir_ctx, def, context, channel_handles)?
        }
        (HandleKind::BoxedEnum(def), Some((p, args))) => {
            classify_enum_unboxed_applied(mir_ctx, p, def, args, context, channel_handles)?
        }
        (HandleKind::BoxedEnum(def), None) => {
            classify_enum_unboxed(mir_ctx, def, context, channel_handles)?
        }
        _ => return Err(refuse("place-projection-non-boxed", context)),
    };
    match repr {
        ValueRepr::Physical(layout) => Ok(layout),
        _ => Err(refuse("place-projection-non-boxed", context)),
    }
}

/// Return `true` when duplicating `repr` requires the memoized graph deep-copy path.
pub(crate) fn repr_needs_deep_copy(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    repr: &ValueRepr,
    opt_ty: Option<TypeId>,
    channel_handles: &HashSet<TypeId>,
    visited: &mut HashSet<(bool, DefId, Option<TypeId>)>,
) -> bool {
    match repr {
        ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Scalar(_) => false,
        ValueRepr::Handle(kind) => matches!(
            kind,
            HandleKind::BoxedStruct(_)
                | HandleKind::BoxedEnum(_)
                | HandleKind::Map
                | HandleKind::Ledger
                | HandleKind::Set
        ),
        ValueRepr::RuntimeArray(_) => true,
        ValueRepr::Physical(layout) => {
            physical_needs_deep_copy(mir_ctx, types, layout, opt_ty, channel_handles, visited)
        }
    }
}

fn physical_needs_deep_copy(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    layout: &PhysicalLayout,
    opt_ty: Option<TypeId>,
    channel_handles: &HashSet<TypeId>,
    visited: &mut HashSet<(bool, DefId, Option<TypeId>)>,
) -> bool {
    let peeled = opt_ty.and_then(|t| peel_aliases(mir_ctx, t));
    match &layout.kind {
        AggregateLayoutKind::WideLimbs { .. } => false,
        AggregateLayoutKind::Record(fields) => fields.iter().any(|f| {
            let f_ty = peeled.and_then(|p| match types.get(p) {
                Type::Record(map) => map.get(&f.name).copied(),
                _ => None,
            });
            repr_needs_deep_copy(mir_ctx, types, &f.repr, f_ty, channel_handles, visited)
        }),
        AggregateLayoutKind::Struct { def, fields } => {
            if !visited.insert((false, *def, peeled)) {
                return true;
            }
            fields.iter().any(|f| {
                let f_ty = peeled.and_then(|p| {
                    resolve_nominal_field_ty(mir_ctx, p, f.name, "deep-copy")
                        .ok()
                        .flatten()
                });
                repr_needs_deep_copy(mir_ctx, types, &f.repr, f_ty, channel_handles, visited)
            })
        }
        AggregateLayoutKind::Enum { def, variants, .. } => {
            if !visited.insert((true, *def, peeled)) {
                return true;
            }
            variants.iter().any(|v| {
                v.fields.iter().any(|f| {
                    let f_ty = peeled.and_then(|p| {
                        resolve_variant_field_ty(mir_ctx, p, v.def, f.name, "deep-copy")
                            .ok()
                            .flatten()
                    });
                    repr_needs_deep_copy(mir_ctx, types, &f.repr, f_ty, channel_handles, visited)
                })
            })
        }
        AggregateLayoutKind::Tuple(members) => members.iter().enumerate().any(|(idx, m)| {
            let m_ty = peeled.and_then(|p| match types.get(p) {
                Type::Tuple(elems) => elems.get(idx).copied(),
                _ => None,
            });
            repr_needs_deep_copy(mir_ctx, types, &m.repr, m_ty, channel_handles, visited)
        }),
        AggregateLayoutKind::BoundedArray { elem, .. } => {
            let e_ty = peeled.and_then(|p| match types.get(p) {
                Type::BoundedArray { element, .. } => Some(*element),
                _ => None,
            });
            repr_needs_deep_copy(mir_ctx, types, elem, e_ty, channel_handles, visited)
        }
        AggregateLayoutKind::Option {
            payload,
            payload_ty,
            ..
        } => repr_needs_deep_copy(
            mir_ctx,
            types,
            payload,
            Some(*payload_ty),
            channel_handles,
            visited,
        ),
        AggregateLayoutKind::Union { members, .. } => members
            .iter()
            .any(|m| repr_needs_deep_copy(mir_ctx, types, &m.repr, m.ty, channel_handles, visited)),
    }
}

fn array_elem_ty(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    opt_ty: Option<TypeId>,
) -> Option<TypeId> {
    let p = peel_aliases(mir_ctx, opt_ty?)?;
    match types.get(p) {
        Type::Array(e)
        | Type::BoundedArray { element: e, .. }
        | Type::RangedArray { element: e, .. }
        | Type::Cursor(e)
        | Type::AsyncCursor(e, _) => Some(*e),
        _ => None,
    }
}

fn map_kv_tys(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    opt_ty: Option<TypeId>,
) -> Option<(TypeId, TypeId)> {
    let p = peel_aliases(mir_ctx, opt_ty?)?;
    match types.get(p) {
        Type::Map(k, v) | Type::Ledger(k, v) => Some((*k, *v)),
        _ => None,
    }
}

fn set_elem_ty(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    opt_ty: Option<TypeId>,
) -> Option<TypeId> {
    let p = peel_aliases(mir_ctx, opt_ty?)?;
    match types.get(p) {
        Type::Set(e) => Some(*e),
        _ => None,
    }
}

fn ty_needs_deep_copy(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    ty: TypeId,
    channel_handles: &HashSet<TypeId>,
) -> bool {
    let Ok(r) = classify_repr_with_channels(mir_ctx, MirType::semantic(ty), "dc", channel_handles)
    else {
        return false;
    };
    let mut visited = HashSet::new();
    repr_needs_deep_copy(mir_ctx, types, &r, Some(ty), channel_handles, &mut visited)
}

fn collection_needs_graph(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    repr: &ValueRepr,
    opt_ty: Option<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> bool {
    let mut visited = HashSet::new();
    match repr {
        ValueRepr::RuntimeArray(info) => {
            let e_ty = array_elem_ty(mir_ctx, types, opt_ty);
            repr_needs_deep_copy(
                mir_ctx,
                types,
                &info.elem,
                e_ty,
                channel_handles,
                &mut visited,
            )
        }
        ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger) => {
            map_kv_tys(mir_ctx, types, opt_ty).is_some_and(|(k, v)| {
                ty_needs_deep_copy(mir_ctx, types, k, channel_handles)
                    || ty_needs_deep_copy(mir_ctx, types, v, channel_handles)
            })
        }
        ValueRepr::Handle(HandleKind::Set) => set_elem_ty(mir_ctx, types, opt_ty)
            .is_some_and(|e| ty_needs_deep_copy(mir_ctx, types, e, channel_handles)),
        _ => false,
    }
}

/// Return `true` when `entries` cover `[0, total_size)` with no gaps or overlapping writes.
fn entries_cover_layout<'a>(
    total_size: u32,
    entries: impl IntoIterator<Item = (u32, &'a ValueRepr)>,
) -> bool {
    if total_size == 0 {
        return false;
    }
    let mut ranges = Vec::new();
    for (offset, repr) in entries {
        if !repr_fully_covers_bytes(repr) {
            return false;
        }
        let Some(end) = offset.checked_add(repr.storage_size()) else {
            return false;
        };
        if end > offset {
            ranges.push((offset, end));
        }
    }
    ranges.sort_unstable();
    let mut covered_until: u32 = 0;
    for (start, end) in ranges {
        if start != covered_until || end > total_size {
            return false;
        }
        covered_until = end;
    }
    covered_until == total_size
}

pub(crate) fn repr_fully_covers_bytes(repr: &ValueRepr) -> bool {
    match repr {
        ValueRepr::Void
        | ValueRepr::Nil
        | ValueRepr::Never
        | ValueRepr::Scalar(_)
        | ValueRepr::Handle(_)
        | ValueRepr::RuntimeArray(_) => true,
        ValueRepr::Physical(layout) => physical_fully_covers_bytes(layout),
    }
}

fn physical_fully_covers_bytes(layout: &PhysicalLayout) -> bool {
    if layout.size == 0 {
        return true;
    }
    match &layout.kind {
        // WHY: `WideLimbsHeader` is packed (u16 + u8 + u8 + u32 = 8 B, zero padding)
        // followed immediately by `ceil(bits / 64)` contiguous `u64` limbs.
        AggregateLayoutKind::WideLimbs { bits, .. } => {
            *bits > 0 && layout.size == 8 + u32::from(*bits).div_ceil(64) * 8
        }
        AggregateLayoutKind::Record(fields) | AggregateLayoutKind::Struct { fields, .. } => {
            entries_cover_layout(layout.size, fields.iter().map(|f| (f.offset, &f.repr)))
        }
        AggregateLayoutKind::Tuple(members) => {
            entries_cover_layout(layout.size, members.iter().map(|m| (m.offset, &m.repr)))
        }
        // EDGE: Options, enums, unions, and bounded arrays may carry alignment padding
        // or inactive payload/element bytes, so keep the zero-fill.
        AggregateLayoutKind::BoundedArray { .. }
        | AggregateLayoutKind::Option { .. }
        | AggregateLayoutKind::Enum { .. }
        | AggregateLayoutKind::Union { .. } => false,
    }
}

/// Return `true` when `layout.size > 0` and `named` initializes every byte of
/// `[0, layout.size)` without duplicates, gaps, overlaps, or inner padding.
fn named_fields_cover_layout(
    layout: &PhysicalLayout,
    fields: &[crate::layout::FieldLayout],
    named: &[radix_mir_core::MirNamedOperand],
) -> bool {
    let mut seen = HashSet::with_capacity(named.len());
    let mut entries = Vec::with_capacity(named.len());
    for item in named {
        if !seen.insert(item.name) {
            return false;
        }
        let Some(field) = fields.iter().find(|f| f.name == item.name) else {
            return false;
        };
        entries.push((field.offset, &field.repr));
    }
    entries_cover_layout(layout.size, entries)
}

impl FnLowerer<'_> {
    /// Allocate and initialize an arena-boxed nominal `struct` (`HandleKind::BoxedStruct`).
    pub(crate) fn lower_boxed_struct_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        def: DefId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let MirAggregateFields::Named(named) = &aggregate.fields else {
            return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
        };
        let layout = unbox_nominal_for_ty(
            self.mir_ctx,
            HandleKind::BoxedStruct(def),
            Some(aggregate.ty.semantic_id()),
            &self.name,
            self.channel_handles,
        )?;
        let AggregateLayoutKind::Struct { fields, .. } = &layout.kind else {
            return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
        };
        if layout.size == 0 && fields.is_empty() && named.is_empty() {
            // Zero-field boxed structs carry no mutable storage; share a static
            // non-null sentinel instead of allocating a 1-byte arena slot.
            let zst_id = self.data.intern_raw_bytes(&[0]);
            let box_ptr = self.emit_data_addr(&mut cursor.insts, zst_id);
            let dest = self.resolve_place_typed(destination, cursor, completed)?;
            return self.write_resolved_place(
                dest,
                LoweredValue::Handle {
                    ptr: box_ptr,
                    kind: HandleKind::BoxedStruct(def),
                },
                cursor,
                completed,
            );
        }
        let box_size = layout.size.max(1);
        let box_ptr = self.emit_arena_alloc(&mut cursor.insts, box_size, layout.align.max(1));
        if !named_fields_cover_layout(&layout, fields, named) {
            self.emit_mem_zero(&mut cursor.insts, box_ptr, box_size);
        }
        for item in named {
            let Some(field) = fields.iter().find(|f| f.name == item.name) else {
                return Err(refuse("aggregate-construct-unknown-field", &self.name));
            };
            let val =
                self.lower_typed_operand(&item.value, cursor, completed, Some(&field.repr))?;
            self.store_into_offset(box_ptr, field.offset, &field.repr, val, cursor, completed)?;
        }
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: box_ptr,
                kind: HandleKind::BoxedStruct(def),
            },
            cursor,
            completed,
        )
    }

    /// Lower `MirIntrinsic::Duplicate` with memoized graph-preserving deep copy.
    pub(crate) fn lower_duplicate(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-duplicate", &self.name));
        };
        let opt_ty = self
            .operand_type_id(arg)
            .or_else(|| Some(return_ty.semantic_id()));
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        let repr = match &val {
            LoweredValue::Void => ValueRepr::Void,
            LoweredValue::Nil => ValueRepr::Nil,
            LoweredValue::Scalar(_, info) => ValueRepr::Scalar(*info),
            LoweredValue::Handle { kind, .. } => ValueRepr::Handle(*kind),
            LoweredValue::Physical { layout, .. } => ValueRepr::Physical(layout.clone()),
            LoweredValue::RuntimeArray { .. } => {
                let ty_id = opt_ty.ok_or_else(|| refuse("runtime-call-duplicate", &self.name))?;
                classify_repr_with_channels(
                    self.mir_ctx,
                    MirType::semantic(ty_id),
                    &self.name,
                    self.channel_handles,
                )?
            }
        };
        let mut visited = HashSet::new();
        let needs_graph = match &repr {
            ValueRepr::Handle(HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)) => true,
            ValueRepr::RuntimeArray(_)
            | ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger | HandleKind::Set) => {
                collection_needs_graph(
                    self.mir_ctx,
                    self.types,
                    &repr,
                    opt_ty,
                    self.channel_handles,
                )
            }
            ValueRepr::Physical(_) => repr_needs_deep_copy(
                self.mir_ctx,
                self.types,
                &repr,
                opt_ty,
                self.channel_handles,
                &mut visited,
            ),
            _ => false,
        };
        let cloned = if !needs_graph {
            self.lower_duplicate_fast(val, &mut cursor.insts)?
        } else {
            let memo_slot = self.emit_new_memo_slot(&mut cursor.insts);
            self.emit_deep_copy(val, opt_ty, &repr, memo_slot, cursor, completed)?
        };
        self.write_opt_dest(destination, cloned, cursor, completed)
    }

    /// Deep-copy handle-bearing elements when spreading a runtime array into another,
    /// keeping `array_extend` only for reprs without inner handles or inline physical storage.
    pub(crate) fn lower_runtime_array_spread_from_array(
        &mut self,
        handle: ValId,
        src_handle: ValId,
        op: &MirOperand,
        info: &RuntimeArrayInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let (elem_ty, memo_slot) = self.begin_spread_deep_copy(op, &info.elem, &mut cursor.insts);
        if memo_slot.is_none() && !matches!(*info.elem, ValueRepr::Physical(_)) {
            let imp = self.imports.array_extend();
            return Ok(self.call_rt_import_val(
                &mut cursor.insts,
                imp,
                &[handle, src_handle],
                Ty::Ptr,
            ));
        }
        let src_len = self.emit_array_length(&mut cursor.insts, src_handle);
        let handle_addr = self.emit_ptr_slot(&mut cursor.insts, handle);
        let elem_clone = (*info.elem).clone();
        self.emit_for_range_loop(src_len, cursor, completed, |this, idx, bc, bcomp| {
            let raw = this.emit_array_get(&mut bc.insts, src_handle, idx);
            let val = this.decode_array_elem_value(&mut bc.insts, raw, &elem_clone);
            let encoded =
                this.encode_spread_elem(val, elem_ty, &elem_clone, memo_slot, bc, bcomp)?;
            let cur_h = this.load_ptr_raw(&mut bc.insts, handle_addr);
            let next_h = this.emit_array_push(&mut bc.insts, cur_h, encoded);
            this.store_ptr_raw(&mut bc.insts, handle_addr, next_h);
            Ok(())
        })?;
        Ok(self.load_ptr_raw(&mut cursor.insts, handle_addr))
    }

    pub(crate) fn begin_spread_deep_copy(
        &mut self,
        op: &MirOperand,
        elem_repr: &ValueRepr,
        insts: &mut Vec<Inst>,
    ) -> (Option<TypeId>, Option<ValId>) {
        let elem_ty = self
            .operand_type_id(op)
            .and_then(|t| array_elem_ty(self.mir_ctx, self.types, Some(t)));
        let mut visited = HashSet::new();
        let needs_dc = repr_needs_deep_copy(
            self.mir_ctx,
            self.types,
            elem_repr,
            elem_ty,
            self.channel_handles,
            &mut visited,
        );
        (elem_ty, needs_dc.then(|| self.emit_new_memo_slot(insts)))
    }

    pub(crate) fn encode_spread_elem(
        &mut self,
        val: LoweredValue,
        elem_ty: Option<TypeId>,
        elem_repr: &ValueRepr,
        memo_slot: Option<ValId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let copied = match memo_slot {
            Some(memo) => self.emit_deep_copy(val, elem_ty, elem_repr, memo, cursor, completed)?,
            None => val,
        };
        self.encode_array_elem_value(copied, elem_repr, cursor, completed)
    }

    fn emit_bytes_deep_copy(
        &mut self,
        ptr: ValId,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        if self.arena_val.is_none() {
            return Err(refuse("runtime-call-duplicate", &self.name));
        }
        let len = self.load_i64(insts, ptr);
        let hdr = self.emit_const(insts, Constant::I64(8));
        let total = self.emit_tagged(
            insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: len,
                rhs: hdr,
            },
        );
        let align = self.emit_const(insts, Constant::I64(8));
        let imp = self.imports.arena_alloc();
        let new_ptr = self.call_rt_import_val(insts, imp, &[total, align], Ty::Ptr);
        self.store_i64(insts, new_ptr, len);
        let src_data = self.emit_ptr_offset(insts, ptr, 8);
        let dst_data = self.emit_ptr_offset(insts, new_ptr, 8);
        insts.push(Inst {
            results: vec![],
            op: Op::MemCopy {
                dst: dst_data,
                src: src_data,
                len,
            },
        });
        Ok(new_ptr)
    }

    fn lower_duplicate_fast(
        &mut self,
        val: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        Ok(match val {
            LoweredValue::Void | LoweredValue::Nil | LoweredValue::Scalar(_, _) => val,
            LoweredValue::Physical { addr, layout, .. } => {
                let (addr, base_place) = self.snapshot_physical_val(insts, addr, &layout);
                LoweredValue::Physical {
                    addr,
                    layout,
                    base_place,
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => {
                let imp = self.imports.text_duplicate();
                LoweredValue::Handle {
                    ptr: self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr),
                    kind: HandleKind::Text,
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Bytes,
            } => LoweredValue::Handle {
                ptr: self.emit_bytes_deep_copy(ptr, insts)?,
                kind: HandleKind::Bytes,
            },
            LoweredValue::Handle {
                ptr,
                kind: kind @ (HandleKind::Map | HandleKind::Ledger),
            } => {
                let imp = self.imports.map_duplicate();
                LoweredValue::Handle {
                    ptr: self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr),
                    kind,
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Set,
            } => {
                let imp = self.imports.set_duplicate();
                LoweredValue::Handle {
                    ptr: self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr),
                    kind: HandleKind::Set,
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Tensor,
            } => LoweredValue::Handle {
                ptr: self.emit_tensor_duplicate(insts, ptr),
                kind: HandleKind::Tensor,
            },
            LoweredValue::Handle { ptr, kind } => LoweredValue::Handle { ptr, kind },
            LoweredValue::RuntimeArray { handle, info } => {
                let imp = self.imports.array_duplicate();
                LoweredValue::RuntimeArray {
                    handle: self.call_rt_import_val(insts, imp, &[handle], Ty::Ptr),
                    info,
                }
            }
        })
    }

    pub(crate) fn emit_arena_promote_boxed(
        &mut self,
        insts: &mut Vec<Inst>,
        child: ValId,
        ptr: ValId,
        kind: HandleKind,
        arena: ValId,
        opt_ty: Option<TypeId>,
    ) -> ValId {
        let (is_enum, def) = match kind {
            HandleKind::BoxedStruct(d) => (false, d),
            HandleKind::BoxedEnum(d) => (true, d),
            _ => return ptr,
        };
        let key_ty = opt_ty
            .and_then(|t| peel_aliases(self.mir_ctx, t))
            .filter(|p| matches!(self.types.get(*p), Type::Applied(_, _)));
        let key = DeepCopyKey {
            is_enum,
            def,
            opt_ty: key_ty,
            is_promote: true,
        };
        let helper_id = self.get_or_enqueue_deep_copy_helper(key);
        let memo_slot = self.emit_new_memo_slot(insts);
        let out = self.alloc_val();
        insts.push(Inst {
            results: vec![(out, Ty::Ptr)],
            op: Op::Call {
                func: helper_id,
                args: vec![arena, child, ptr, memo_slot],
            },
        });
        out
    }

    /// Promote any returning/writeback pointer handle or runtime collection out of `child`,
    /// preserving `Type::Applied` args for boxed nominals and walking collections that
    /// transitively contain `BoxedStruct`/`BoxedEnum` pointers so nothing stays dangling.
    pub(crate) fn emit_arena_promote_value(
        &mut self,
        child: ValId,
        ptr: ValId,
        repr: &ValueRepr,
        opt_ty: Option<TypeId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match repr {
            ValueRepr::Handle(k @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_))) => {
                let arena = self
                    .arena_val
                    .ok_or_else(|| refuse("arena-non-promotable-return", &self.name))?;
                Ok(self.emit_arena_promote_boxed(&mut cursor.insts, child, ptr, *k, arena, opt_ty))
            }
            ValueRepr::RuntimeArray(_)
            | ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger | HandleKind::Set)
                if self.collection_needs_boxed_promote(repr, opt_ty) =>
            {
                let memo_slot = self.emit_new_memo_slot(&mut cursor.insts);
                let val = match repr {
                    ValueRepr::RuntimeArray(info) => LoweredValue::RuntimeArray {
                        handle: ptr,
                        info: info.clone(),
                    },
                    ValueRepr::Handle(k) => LoweredValue::Handle { ptr, kind: *k },
                    _ => return Err(refuse("runtime-call-promote", &self.name)),
                };
                match self.emit_graph_value(
                    GraphOp::Promote { child },
                    val,
                    opt_ty,
                    repr,
                    memo_slot,
                    cursor,
                    completed,
                )? {
                    LoweredValue::RuntimeArray { handle, .. }
                    | LoweredValue::Handle { ptr: handle, .. } => Ok(handle),
                    _ => Ok(ptr),
                }
            }
            _ => self.emit_arena_promote_ptr(&mut cursor.insts, child, ptr, repr),
        }
    }

    /// Write back `MutRef` parameter out-slots with `opt_ty`-aware arena promotion.
    pub(crate) fn emit_mut_ref_writebacks(
        &mut self,
        child: Option<ValId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        use crate::aggregate::LocalStorage;
        let entries = self.mut_ref_out_slots.clone();
        for (local_id, addr_slot) in entries {
            let out_addr = self.load_slot(&mut cursor.insts, addr_slot, Ty::Ptr);
            let storage = self.local_storage[&local_id].clone();
            let opt_ty = self.local_tys.get(&local_id).copied();
            match storage {
                LocalStorage::Void | LocalStorage::Nil => {}
                LocalStorage::Scalar { slot, info } => {
                    let val = self.load_slot(&mut cursor.insts, slot, info.ty);
                    self.store_through(&mut cursor.insts, out_addr, val);
                }
                LocalStorage::RuntimeArray { slot, info } => {
                    let mut h = self.load_slot(&mut cursor.insts, slot, Ty::Ptr);
                    if let Some(c) = child {
                        h = self.emit_arena_promote_value(
                            c,
                            h,
                            &ValueRepr::RuntimeArray(info),
                            opt_ty,
                            cursor,
                            completed,
                        )?;
                    }
                    self.store_through(&mut cursor.insts, out_addr, h);
                }
                LocalStorage::Handle { slot, kind } => {
                    let mut p = self.load_slot(&mut cursor.insts, slot, Ty::Ptr);
                    if let Some(c) = child {
                        p = self.emit_arena_promote_value(
                            c,
                            p,
                            &ValueRepr::Handle(kind),
                            opt_ty,
                            cursor,
                            completed,
                        )?;
                    }
                    self.store_through(&mut cursor.insts, out_addr, p);
                }
                LocalStorage::Physical { slot, layout } => {
                    let src_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                    self.emit_mem_copy(&mut cursor.insts, out_addr, src_addr, layout.size);
                    if let Some(c) = child {
                        self.emit_arena_promote_physical_with_ty(
                            c, out_addr, &layout, opt_ty, cursor, completed,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Promote a `PhysicalLayout` in-place out of `child` with full `opt_ty` propagation.
    pub(crate) fn emit_arena_promote_physical_with_ty(
        &mut self,
        child: ValId,
        base_addr: ValId,
        layout: &PhysicalLayout,
        opt_ty: Option<TypeId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if !physical_needs_arena_promote(layout) {
            return Ok(());
        }
        let memo_slot = self.emit_new_memo_slot(&mut cursor.insts);
        self.emit_graph_physical(
            GraphOp::Promote { child },
            base_addr,
            opt_ty,
            layout,
            memo_slot,
            cursor,
            completed,
        )
    }

    fn collection_needs_boxed_promote(&self, repr: &ValueRepr, opt_ty: Option<TypeId>) -> bool {
        let mut vis = HashSet::new();
        match repr {
            ValueRepr::RuntimeArray(info) => {
                let e_ty = array_elem_ty(self.mir_ctx, self.types, opt_ty);
                self.repr_contains_boxed(&info.elem, e_ty, &mut vis)
            }
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger) => {
                map_kv_tys(self.mir_ctx, self.types, opt_ty).is_some_and(|(k, v)| {
                    self.ty_contains_boxed(k, &mut vis) || self.ty_contains_boxed(v, &mut vis)
                })
            }
            ValueRepr::Handle(HandleKind::Set) => set_elem_ty(self.mir_ctx, self.types, opt_ty)
                .is_some_and(|e| self.ty_contains_boxed(e, &mut vis)),
            _ => false,
        }
    }

    fn ty_contains_boxed(
        &self,
        ty: TypeId,
        vis: &mut HashSet<(bool, DefId, Option<TypeId>)>,
    ) -> bool {
        let Ok(r) = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(ty),
            &self.name,
            self.channel_handles,
        ) else {
            return false;
        };
        self.repr_contains_boxed(&r, Some(ty), vis)
    }

    fn repr_contains_boxed(
        &self,
        repr: &ValueRepr,
        opt_ty: Option<TypeId>,
        vis: &mut HashSet<(bool, DefId, Option<TypeId>)>,
    ) -> bool {
        let peeled = opt_ty.and_then(|t| peel_aliases(self.mir_ctx, t));
        match repr {
            ValueRepr::Handle(HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)) => true,
            ValueRepr::RuntimeArray(info) => {
                let e_ty = array_elem_ty(self.mir_ctx, self.types, opt_ty);
                self.repr_contains_boxed(&info.elem, e_ty, vis)
            }
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger) => {
                map_kv_tys(self.mir_ctx, self.types, opt_ty).is_some_and(|(k, v)| {
                    self.ty_contains_boxed(k, vis) || self.ty_contains_boxed(v, vis)
                })
            }
            ValueRepr::Handle(HandleKind::Set) => set_elem_ty(self.mir_ctx, self.types, opt_ty)
                .is_some_and(|e| self.ty_contains_boxed(e, vis)),
            ValueRepr::Physical(layout) => match &layout.kind {
                AggregateLayoutKind::WideLimbs { .. } => false,
                AggregateLayoutKind::Record(fields) => fields.iter().any(|f| {
                    let ft = peeled.and_then(|p| match self.types.get(p) {
                        Type::Record(m) => m.get(&f.name).copied(),
                        _ => None,
                    });
                    self.repr_contains_boxed(&f.repr, ft, vis)
                }),
                AggregateLayoutKind::Struct { def, fields } => {
                    if !vis.insert((false, *def, peeled)) {
                        return true;
                    }
                    fields.iter().any(|f| {
                        let ft = peeled.and_then(|p| {
                            resolve_nominal_field_ty(self.mir_ctx, p, f.name, "pm")
                                .ok()
                                .flatten()
                        });
                        self.repr_contains_boxed(&f.repr, ft, vis)
                    })
                }
                AggregateLayoutKind::Enum { def, variants, .. } => {
                    if !vis.insert((true, *def, peeled)) {
                        return true;
                    }
                    variants.iter().any(|v| {
                        v.fields.iter().any(|f| {
                            let ft = peeled.and_then(|p| {
                                resolve_variant_field_ty(self.mir_ctx, p, v.def, f.name, "pm")
                                    .ok()
                                    .flatten()
                            });
                            self.repr_contains_boxed(&f.repr, ft, vis)
                        })
                    })
                }
                AggregateLayoutKind::Tuple(members) => members.iter().enumerate().any(|(i, m)| {
                    let mt = peeled.and_then(|p| match self.types.get(p) {
                        Type::Tuple(elems) => elems.get(i).copied(),
                        _ => None,
                    });
                    self.repr_contains_boxed(&m.repr, mt, vis)
                }),
                AggregateLayoutKind::BoundedArray { elem, .. } => {
                    let et = array_elem_ty(self.mir_ctx, self.types, opt_ty);
                    self.repr_contains_boxed(elem, et, vis)
                }
                AggregateLayoutKind::Option {
                    payload,
                    payload_ty,
                    ..
                } => self.repr_contains_boxed(payload, Some(*payload_ty), vis),
                AggregateLayoutKind::Union { members, .. } => members
                    .iter()
                    .any(|m| self.repr_contains_boxed(&m.repr, m.ty, vis)),
            },
            _ => false,
        }
    }

    fn get_or_enqueue_deep_copy_helper(&mut self, key: DeepCopyKey) -> FuncId {
        if let Some(&id) = self.aux.deep_copy_map.get(&key) {
            return id;
        }
        let id = FuncId(self.aux.next_func_id);
        self.aux.next_func_id = self.aux.next_func_id.wrapping_add(1);
        self.aux.deep_copy_map.insert(key, id);
        self.aux
            .pending_deep_copies
            .push(DeepCopyEntry { func_id: id, key });
        id
    }

    fn finish_jump(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        target: BlockId,
        args: Vec<ValId>,
    ) {
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump { target, args },
        });
    }

    fn finish_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        cond: ValId,
        then_bb: BlockId,
        then_args: Vec<ValId>,
        else_bb: BlockId,
    ) {
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args: vec![],
            },
        });
    }

    fn emit_ptr_slot(&mut self, insts: &mut Vec<Inst>, val: ValId) -> ValId {
        let slot = self.alloc_layout_slot(8, 8);
        let addr = self.emit_stack_addr(insts, slot);
        self.store_ptr_raw(insts, addr, val);
        addr
    }

    fn store_ptr_raw(&self, insts: &mut Vec<Inst>, addr: ValId, val: ValId) {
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

    fn load_ptr_raw(&mut self, insts: &mut Vec<Inst>, addr: ValId) -> ValId {
        let out = self.alloc_val();
        insts.push(Inst {
            results: vec![(out, Ty::Ptr)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        out
    }

    fn emit_new_memo_slot(&mut self, insts: &mut Vec<Inst>) -> ValId {
        let k = self.emit_const(insts, Constant::I32(VALUE_KIND_I64 as i32));
        let imp = self.imports.map_new();
        let memo = self.call_rt_import_val(insts, imp, &[k, k], Ty::Ptr);
        self.emit_ptr_slot(insts, memo)
    }

    fn memo_lookup_or_miss(
        &mut self,
        src_ptr: ValId,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> (ValId, BlockId, ValId) {
        let key = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, src_ptr, Ty::I64);
        let memo = self.load_ptr_raw(&mut cursor.insts, memo_slot);
        let contains = self.imports.map_contains();
        let has = self.call_rt_import_val(&mut cursor.insts, contains, &[memo, key], Ty::I8);
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let is_hit = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, has, zero);
        let (hit_bb, miss_bb, merge_bb) =
            (self.alloc_block(), self.alloc_block(), self.alloc_block());
        let merged = self.alloc_val();
        self.finish_branch(cursor, completed, is_hit, hit_bb, vec![], miss_bb);
        let mut hit_insts = Vec::new();
        let m_hit = self.load_ptr_raw(&mut hit_insts, memo_slot);
        let get_imp = self.imports.map_get();
        let bits = self.call_rt_import_val(&mut hit_insts, get_imp, &[m_hit, key], Ty::I64);
        let ptr = self.emit_convert(&mut hit_insts, ConvertOp::Bitcast, bits, Ty::Ptr);
        completed.push(Block {
            id: hit_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: hit_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![ptr],
            },
        });
        cursor.cur_bb_id = miss_bb;
        (key, merge_bb, merged)
    }

    fn memo_store(&mut self, insts: &mut Vec<Inst>, memo_slot: ValId, key: ValId, dst_ptr: ValId) {
        let bits = self.emit_convert(insts, ConvertOp::Bitcast, dst_ptr, Ty::I64);
        let memo = self.load_ptr_raw(insts, memo_slot);
        let put = self.imports.map_put();
        let next = self.call_rt_import_val(insts, put, &[memo, key, bits], Ty::Ptr);
        self.store_ptr_raw(insts, memo_slot, next);
    }

    fn emit_for_range_loop(
        &mut self,
        len: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        body: impl FnOnce(&mut Self, ValId, &mut BlockCursor, &mut Vec<Block>) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        let i0 = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let (hdr_bb, body_bb, exit_bb) =
            (self.alloc_block(), self.alloc_block(), self.alloc_block());
        let idx = self.alloc_val();
        self.finish_jump(cursor, completed, hdr_bb, vec![i0]);
        let mut hdr_insts = Vec::new();
        let cond = self.emit_cmp(&mut hdr_insts, CmpOp::SLt, idx, len);
        completed.push(Block {
            id: hdr_bb,
            hint: BlockHint::Normal,
            params: vec![(idx, Ty::I64)],
            insts: hdr_insts,
            term: Term::Branch {
                cond,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });
        cursor.cur_bb_id = body_bb;
        body(self, idx, cursor, completed)?;
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let next = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(next, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: idx,
                rhs: one,
            },
        });
        self.finish_jump(cursor, completed, hdr_bb, vec![next]);
        cursor.cur_bb_id = exit_bb;
        Ok(())
    }

    fn emit_deep_copy_handle_with_memo(
        &mut self,
        handle: ValId,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        build: impl FnOnce(
            &mut Self,
            ValId,
            &mut BlockCursor,
            &mut Vec<Block>,
        ) -> Result<ValId, LowerError>,
    ) -> Result<ValId, LowerError> {
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let is_null = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, handle, null_ptr);
        let (non_null_bb, outer_merge_bb) = (self.alloc_block(), self.alloc_block());
        let outer_res = self.alloc_val();
        self.finish_branch(
            cursor,
            completed,
            is_null,
            outer_merge_bb,
            vec![null_ptr],
            non_null_bb,
        );
        cursor.cur_bb_id = non_null_bb;
        let (key, merge_bb, merged) =
            self.memo_lookup_or_miss(handle, memo_slot, cursor, completed);
        let dst = build(self, key, cursor, completed)?;
        self.finish_jump(cursor, completed, merge_bb, vec![dst]);
        completed.push(Block {
            id: merge_bb,
            hint: BlockHint::Normal,
            params: vec![(merged, Ty::Ptr)],
            insts: vec![],
            term: Term::Jump {
                target: outer_merge_bb,
                args: vec![merged],
            },
        });
        cursor.cur_bb_id = outer_merge_bb;
        cursor.cur_bb_params = vec![(outer_res, Ty::Ptr)];
        Ok(outer_res)
    }

    fn emit_deep_copy(
        &mut self,
        val: LoweredValue,
        opt_ty: Option<TypeId>,
        repr: &ValueRepr,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        self.emit_graph_value(
            GraphOp::DeepCopy,
            val,
            opt_ty,
            repr,
            memo_slot,
            cursor,
            completed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_graph_value(
        &mut self,
        op: GraphOp,
        val: LoweredValue,
        opt_ty: Option<TypeId>,
        repr: &ValueRepr,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match (op, repr, val) {
            (
                _,
                ValueRepr::Handle(
                    kind @ (HandleKind::BoxedStruct(def) | HandleKind::BoxedEnum(def)),
                ),
                LoweredValue::Handle { ptr, .. },
            ) => {
                let key_ty = opt_ty
                    .and_then(|t| peel_aliases(self.mir_ctx, t))
                    .filter(|p| matches!(self.types.get(*p), Type::Applied(_, _)));
                let is_promote = matches!(op, GraphOp::Promote { .. });
                let helper = self.get_or_enqueue_deep_copy_helper(DeepCopyKey {
                    is_enum: matches!(kind, HandleKind::BoxedEnum(_)),
                    def: *def,
                    opt_ty: key_ty,
                    is_promote,
                });
                let mut args = Vec::with_capacity(4);
                if let Some(arena) = self.arena_val {
                    args.push(arena);
                } else if is_promote {
                    return Err(refuse("runtime-call-duplicate", &self.name));
                }
                if let GraphOp::Promote { child } = op {
                    args.push(child);
                }
                args.push(ptr);
                args.push(memo_slot);
                let out = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(out, Ty::Ptr)],
                    op: Op::Call { func: helper, args },
                });
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: *kind,
                })
            }
            (
                GraphOp::DeepCopy,
                ValueRepr::Handle(HandleKind::Text),
                LoweredValue::Handle { ptr, .. },
            ) => {
                let imp = self.imports.text_duplicate();
                Ok(LoweredValue::Handle {
                    ptr: self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr),
                    kind: HandleKind::Text,
                })
            }
            (
                GraphOp::DeepCopy,
                ValueRepr::Handle(HandleKind::Bytes),
                LoweredValue::Handle { ptr, .. },
            ) => Ok(LoweredValue::Handle {
                ptr: self.emit_bytes_deep_copy(ptr, &mut cursor.insts)?,
                kind: HandleKind::Bytes,
            }),
            (
                GraphOp::DeepCopy,
                ValueRepr::Handle(HandleKind::Tensor),
                LoweredValue::Handle { ptr, .. },
            ) => Ok(LoweredValue::Handle {
                ptr: self.emit_tensor_duplicate(&mut cursor.insts, ptr),
                kind: HandleKind::Tensor,
            }),
            (
                GraphOp::Promote { child },
                ValueRepr::Handle(k),
                LoweredValue::Handle { ptr, .. },
            ) if !matches!(k, HandleKind::Map | HandleKind::Ledger | HandleKind::Set) => {
                let promoted = self.emit_arena_promote_ptr(&mut cursor.insts, child, ptr, repr)?;
                Ok(LoweredValue::Handle {
                    ptr: promoted,
                    kind: *k,
                })
            }
            (_, ValueRepr::RuntimeArray(info), LoweredValue::RuntimeArray { handle, .. }) => {
                let out = self
                    .emit_deep_copy_array(op, handle, info, opt_ty, memo_slot, cursor, completed)?;
                Ok(LoweredValue::RuntimeArray {
                    handle: out,
                    info: info.clone(),
                })
            }
            (
                _,
                ValueRepr::Handle(kind @ (HandleKind::Map | HandleKind::Ledger)),
                LoweredValue::Handle { ptr, .. },
            ) => {
                let out =
                    self.emit_deep_copy_map(op, ptr, *kind, opt_ty, memo_slot, cursor, completed)?;
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: *kind,
                })
            }
            (_, ValueRepr::Handle(HandleKind::Set), LoweredValue::Handle { ptr, .. }) => {
                let out = self.emit_deep_copy_set(op, ptr, opt_ty, memo_slot, cursor, completed)?;
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Set,
                })
            }
            (
                GraphOp::DeepCopy,
                ValueRepr::Physical(layout),
                LoweredValue::Physical { addr, .. },
            ) => {
                let (dst, base_place) = self.snapshot_physical_val(&mut cursor.insts, addr, layout);
                self.emit_graph_physical(op, dst, opt_ty, layout, memo_slot, cursor, completed)?;
                Ok(LoweredValue::Physical {
                    addr: dst,
                    layout: layout.clone(),
                    base_place,
                })
            }
            (
                GraphOp::Promote { child },
                ValueRepr::Physical(layout),
                LoweredValue::Physical { addr, .. },
            ) => {
                let dst = self.emit_arena_alloc(
                    &mut cursor.insts,
                    layout.size.max(1),
                    layout.align.max(1),
                );
                self.emit_mem_copy(&mut cursor.insts, dst, addr, layout.size);
                self.emit_graph_physical(
                    GraphOp::Promote { child },
                    dst,
                    opt_ty,
                    layout,
                    memo_slot,
                    cursor,
                    completed,
                )?;
                Ok(LoweredValue::Physical {
                    addr: dst,
                    layout: layout.clone(),
                    base_place: PhysicalOrigin::Unknown,
                })
            }
            (_, _, other) => Ok(other),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_deep_copy_array(
        &mut self,
        op: GraphOp,
        handle: ValId,
        info: &RuntimeArrayInfo,
        opt_ty: Option<TypeId>,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let e_ty = array_elem_ty(self.mir_ctx, self.types, opt_ty);
        let elem_walk = match op {
            GraphOp::DeepCopy => {
                let mut vis = HashSet::new();
                repr_needs_deep_copy(
                    self.mir_ctx,
                    self.types,
                    &info.elem,
                    e_ty,
                    self.channel_handles,
                    &mut vis,
                )
            }
            GraphOp::Promote { .. } => {
                let mut vis = HashSet::new();
                self.repr_contains_boxed(&info.elem, e_ty, &mut vis)
            }
        };
        let repr = ValueRepr::RuntimeArray(info.clone());
        self.emit_deep_copy_handle_with_memo(
            handle,
            memo_slot,
            cursor,
            completed,
            |this, key, c, comp| {
                if !elem_walk {
                    let out = match op {
                        GraphOp::Promote { child } => {
                            this.emit_arena_promote_ptr(&mut c.insts, child, handle, &repr)?
                        }
                        GraphOp::DeepCopy => {
                            let imp = this.imports.array_duplicate();
                            this.call_rt_import_val(&mut c.insts, imp, &[handle], Ty::Ptr)
                        }
                    };
                    this.memo_store(&mut c.insts, memo_slot, key, out);
                    return Ok(out);
                }
                let dst = this.emit_array_new(&mut c.insts, info.value_kind);
                this.memo_store(&mut c.insts, memo_slot, key, dst);
                let len = this.emit_array_length(&mut c.insts, handle);
                let dst_slot = this.emit_ptr_slot(&mut c.insts, dst);
                this.emit_for_range_loop(len, c, comp, |t, idx, bc, bcomp| {
                    let raw = t.emit_array_get(&mut bc.insts, handle, idx);
                    let ev = t.decode_array_elem_value(&mut bc.insts, raw, &info.elem);
                    let cp = t.emit_graph_value(op, ev, e_ty, &info.elem, memo_slot, bc, bcomp)?;
                    let enc = t.encode_array_elem_value(cp, &info.elem, bc, bcomp)?;
                    let cur = t.load_ptr_raw(&mut bc.insts, dst_slot);
                    let next = t.emit_array_push(&mut bc.insts, cur, enc);
                    t.store_ptr_raw(&mut bc.insts, dst_slot, next);
                    Ok(())
                })?;
                Ok(this.load_ptr_raw(&mut c.insts, dst_slot))
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_deep_copy_map(
        &mut self,
        op: GraphOp,
        handle: ValId,
        kind: HandleKind,
        opt_ty: Option<TypeId>,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let kv = map_kv_tys(self.mir_ctx, self.types, opt_ty);
        let repr = ValueRepr::Handle(kind);
        self.emit_deep_copy_handle_with_memo(
            handle,
            memo_slot,
            cursor,
            completed,
            |this, key, c, comp| {
                let fast = |t: &mut Self, insts: &mut Vec<Inst>| -> Result<ValId, LowerError> {
                    match op {
                        GraphOp::Promote { child } => {
                            t.emit_arena_promote_ptr(insts, child, handle, &repr)
                        }
                        GraphOp::DeepCopy => {
                            let imp = t.imports.map_duplicate();
                            Ok(t.call_rt_import_val(insts, imp, &[handle], Ty::Ptr))
                        }
                    }
                };
                let Some((k_ty, v_ty)) = kv else {
                    let out = fast(this, &mut c.insts)?;
                    this.memo_store(&mut c.insts, memo_slot, key, out);
                    return Ok(out);
                };
                let kr = classify_repr_with_channels(
                    this.mir_ctx,
                    MirType::semantic(k_ty),
                    &this.name,
                    this.channel_handles,
                )?;
                let vr = classify_repr_with_channels(
                    this.mir_ctx,
                    MirType::semantic(v_ty),
                    &this.name,
                    this.channel_handles,
                )?;
                let (k_walk, v_walk) = match op {
                    GraphOp::DeepCopy => (
                        ty_needs_deep_copy(this.mir_ctx, this.types, k_ty, this.channel_handles),
                        ty_needs_deep_copy(this.mir_ctx, this.types, v_ty, this.channel_handles),
                    ),
                    GraphOp::Promote { .. } => {
                        let (mut v1, mut v2) = (HashSet::new(), HashSet::new());
                        (
                            this.repr_contains_boxed(&kr, Some(k_ty), &mut v1),
                            this.repr_contains_boxed(&vr, Some(v_ty), &mut v2),
                        )
                    }
                };
                if !k_walk && !v_walk {
                    let out = fast(this, &mut c.insts)?;
                    this.memo_store(&mut c.insts, memo_slot, key, out);
                    return Ok(out);
                }
                let kk =
                    this.emit_const(&mut c.insts, Constant::I32(repr_abi_value_kind(&kr) as i32));
                let vk =
                    this.emit_const(&mut c.insts, Constant::I32(repr_abi_value_kind(&vr) as i32));
                let new_imp = if kind == HandleKind::Ledger {
                    this.imports.ledger_new()
                } else {
                    this.imports.map_new()
                };
                let dst = this.call_rt_import_val(&mut c.insts, new_imp, &[kk, vk], Ty::Ptr);
                this.memo_store(&mut c.insts, memo_slot, key, dst);
                let keys_imp = this.imports.map_keys();
                let keys = this.call_rt_import_val(&mut c.insts, keys_imp, &[handle], Ty::Ptr);
                let len = this.emit_array_length(&mut c.insts, keys);
                let dst_slot = this.emit_ptr_slot(&mut c.insts, dst);
                this.emit_for_range_loop(len, c, comp, |t, idx, bc, bcomp| {
                    let k_raw = t.emit_array_get(&mut bc.insts, keys, idx);
                    let get_imp = t.imports.map_get();
                    let v_raw =
                        t.call_rt_import_val(&mut bc.insts, get_imp, &[handle, k_raw], Ty::I64);
                    let k_enc = if k_walk
                        || matches!(op, GraphOp::Promote { .. })
                            && FnLowerer::repr_needs_arena_promote(&kr)
                    {
                        let kv = t.decode_array_elem_value(&mut bc.insts, k_raw, &kr);
                        let kc =
                            t.emit_graph_value(op, kv, Some(k_ty), &kr, memo_slot, bc, bcomp)?;
                        t.encode_array_elem_value(kc, &kr, bc, bcomp)?
                    } else {
                        k_raw
                    };
                    let v_enc = if v_walk
                        || matches!(op, GraphOp::Promote { .. })
                            && FnLowerer::repr_needs_arena_promote(&vr)
                    {
                        let vv = t.decode_array_elem_value(&mut bc.insts, v_raw, &vr);
                        let vc =
                            t.emit_graph_value(op, vv, Some(v_ty), &vr, memo_slot, bc, bcomp)?;
                        t.encode_array_elem_value(vc, &vr, bc, bcomp)?
                    } else {
                        v_raw
                    };
                    let cur = t.load_ptr_raw(&mut bc.insts, dst_slot);
                    let put_imp = t.imports.map_put();
                    let next =
                        t.call_rt_import_val(&mut bc.insts, put_imp, &[cur, k_enc, v_enc], Ty::Ptr);
                    t.store_ptr_raw(&mut bc.insts, dst_slot, next);
                    Ok(())
                })?;
                Ok(this.load_ptr_raw(&mut c.insts, dst_slot))
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_deep_copy_set(
        &mut self,
        op: GraphOp,
        handle: ValId,
        opt_ty: Option<TypeId>,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let e_ty = set_elem_ty(self.mir_ctx, self.types, opt_ty);
        let repr = ValueRepr::Handle(HandleKind::Set);
        self.emit_deep_copy_handle_with_memo(
            handle,
            memo_slot,
            cursor,
            completed,
            |this, key, c, comp| {
                let fast = |t: &mut Self, insts: &mut Vec<Inst>| -> Result<ValId, LowerError> {
                    match op {
                        GraphOp::Promote { child } => {
                            t.emit_arena_promote_ptr(insts, child, handle, &repr)
                        }
                        GraphOp::DeepCopy => {
                            let imp = t.imports.set_duplicate();
                            Ok(t.call_rt_import_val(insts, imp, &[handle], Ty::Ptr))
                        }
                    }
                };
                let Some(et) = e_ty else {
                    let out = fast(this, &mut c.insts)?;
                    this.memo_store(&mut c.insts, memo_slot, key, out);
                    return Ok(out);
                };
                let er = classify_repr_with_channels(
                    this.mir_ctx,
                    MirType::semantic(et),
                    &this.name,
                    this.channel_handles,
                )?;
                let walk = match op {
                    GraphOp::DeepCopy => {
                        ty_needs_deep_copy(this.mir_ctx, this.types, et, this.channel_handles)
                    }
                    GraphOp::Promote { .. } => {
                        let mut vis = HashSet::new();
                        this.repr_contains_boxed(&er, Some(et), &mut vis)
                    }
                };
                if !walk {
                    let out = fast(this, &mut c.insts)?;
                    this.memo_store(&mut c.insts, memo_slot, key, out);
                    return Ok(out);
                }
                let ek =
                    this.emit_const(&mut c.insts, Constant::I32(repr_abi_value_kind(&er) as i32));
                let new_imp = this.imports.set_new();
                let dst = this.call_rt_import_val(&mut c.insts, new_imp, &[ek], Ty::Ptr);
                this.memo_store(&mut c.insts, memo_slot, key, dst);
                let keys_imp = this.imports.map_keys();
                let keys = this.call_rt_import_val(&mut c.insts, keys_imp, &[handle], Ty::Ptr);
                let len = this.emit_array_length(&mut c.insts, keys);
                let dst_slot = this.emit_ptr_slot(&mut c.insts, dst);
                this.emit_for_range_loop(len, c, comp, |t, idx, bc, bcomp| {
                    let raw = t.emit_array_get(&mut bc.insts, keys, idx);
                    let ev = t.decode_array_elem_value(&mut bc.insts, raw, &er);
                    let ec = t.emit_graph_value(op, ev, Some(et), &er, memo_slot, bc, bcomp)?;
                    let enc = t.encode_array_elem_value(ec, &er, bc, bcomp)?;
                    let cur = t.load_ptr_raw(&mut bc.insts, dst_slot);
                    let add_imp = t.imports.set_add();
                    let next = t.call_rt_import_val(&mut bc.insts, add_imp, &[cur, enc], Ty::Ptr);
                    t.store_ptr_raw(&mut bc.insts, dst_slot, next);
                    Ok(())
                })?;
                Ok(this.load_ptr_raw(&mut c.insts, dst_slot))
            },
        )
    }

    fn field_needs_op(&self, op: GraphOp, repr: &ValueRepr, opt_ty: Option<TypeId>) -> bool {
        match op {
            GraphOp::DeepCopy => {
                let mut vis = HashSet::new();
                repr_needs_deep_copy(
                    self.mir_ctx,
                    self.types,
                    repr,
                    opt_ty,
                    self.channel_handles,
                    &mut vis,
                )
            }
            GraphOp::Promote { .. } => Self::repr_needs_arena_promote(repr),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_graph_field(
        &mut self,
        op: GraphOp,
        base_addr: ValId,
        offset: u32,
        repr: &ValueRepr,
        opt_ty: Option<TypeId>,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if !self.field_needs_op(op, repr, opt_ty) {
            return Ok(());
        }
        let field_addr = self.emit_ptr_offset(&mut cursor.insts, base_addr, offset);
        match (op, repr) {
            (_, ValueRepr::Physical(inner)) => self
                .emit_graph_physical(op, field_addr, opt_ty, inner, memo_slot, cursor, completed),
            (op, ValueRepr::Handle(_) | ValueRepr::RuntimeArray(_)) => {
                let loaded = self.load_from_addr(&mut cursor.insts, field_addr, repr);
                let res =
                    self.emit_graph_value(op, loaded, opt_ty, repr, memo_slot, cursor, completed)?;
                if let LoweredValue::Handle { ptr, .. }
                | LoweredValue::RuntimeArray { handle: ptr, .. } = res
                {
                    self.store_ptr_raw(&mut cursor.insts, field_addr, ptr);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_graph_physical(
        &mut self,
        op: GraphOp,
        base_addr: ValId,
        opt_ty: Option<TypeId>,
        layout: &PhysicalLayout,
        memo_slot: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let peeled = opt_ty.and_then(|t| peel_aliases(self.mir_ctx, t));
        match &layout.kind {
            AggregateLayoutKind::WideLimbs { .. } => Ok(()),
            AggregateLayoutKind::Record(fields) => {
                for f in fields {
                    let f_ty = peeled.and_then(|p| match self.types.get(p) {
                        Type::Record(map) => map.get(&f.name).copied(),
                        _ => None,
                    });
                    self.emit_graph_field(
                        op, base_addr, f.offset, &f.repr, f_ty, memo_slot, cursor, completed,
                    )?;
                }
                Ok(())
            }
            AggregateLayoutKind::Struct { def, fields } => {
                for f in fields {
                    let f_ty = peeled
                        .and_then(|p| {
                            resolve_nominal_field_ty(self.mir_ctx, p, f.name, &self.name)
                                .ok()
                                .flatten()
                        })
                        .or_else(|| {
                            self.mir_ctx
                                .struct_fields
                                .get(def)
                                .and_then(|m| m.get(&f.name).map(|t| t.semantic_id()))
                        });
                    self.emit_graph_field(
                        op, base_addr, f.offset, &f.repr, f_ty, memo_slot, cursor, completed,
                    )?;
                }
                Ok(())
            }
            AggregateLayoutKind::Tuple(members) => {
                for (i, m) in members.iter().enumerate() {
                    let m_ty = peeled.and_then(|p| match self.types.get(p) {
                        Type::Tuple(elems) => elems.get(i).copied(),
                        _ => None,
                    });
                    self.emit_graph_field(
                        op, base_addr, m.offset, &m.repr, m_ty, memo_slot, cursor, completed,
                    )?;
                }
                Ok(())
            }
            AggregateLayoutKind::BoundedArray {
                elem,
                elem_stride,
                data_offset,
                ..
            } => {
                let e_ty = array_elem_ty(self.mir_ctx, self.types, opt_ty);
                if !self.field_needs_op(op, elem, e_ty) {
                    return Ok(());
                }
                let len = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(len, Ty::I64)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                });
                let (stride_v, off_v) = (*elem_stride, *data_offset);
                self.emit_for_range_loop(len, cursor, completed, |t, idx, bc, bcomp| {
                    let stride = t.emit_const(&mut bc.insts, Constant::I64(i64::from(stride_v)));
                    let eo = t.alloc_val();
                    bc.insts.push(Inst {
                        results: vec![(eo, Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Mul,
                            lhs: idx,
                            rhs: stride,
                        },
                    });
                    let db = t.emit_ptr_offset(&mut bc.insts, base_addr, off_v);
                    let ea = t.alloc_val();
                    bc.insts.push(Inst {
                        results: vec![(ea, Ty::Ptr)],
                        op: Op::PtrAdd {
                            base: db,
                            offset: eo,
                        },
                    });
                    t.emit_graph_field(op, ea, 0, elem, e_ty, memo_slot, bc, bcomp)
                })
            }
            AggregateLayoutKind::Option {
                payload,
                payload_ty,
                payload_offset,
            } => {
                if !self.field_needs_op(op, payload, Some(*payload_ty)) {
                    return Ok(());
                }
                let tag = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag, Ty::I8)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: 0,
                        ty: Ty::I8,
                        flags: MemFlags::natural(),
                    },
                });
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);
                let (some_bb, join_bb) = (self.alloc_block(), self.alloc_block());
                self.finish_branch(cursor, completed, is_some, some_bb, vec![], join_bb);
                cursor.cur_bb_id = some_bb;
                self.emit_graph_field(
                    op,
                    base_addr,
                    *payload_offset,
                    payload,
                    Some(*payload_ty),
                    memo_slot,
                    cursor,
                    completed,
                )?;
                self.finish_jump(cursor, completed, join_bb, vec![]);
                cursor.cur_bb_id = join_bb;
                Ok(())
            }
            AggregateLayoutKind::Enum { variants, .. } => {
                let tag = self.load_i32_tag(&mut cursor.insts, base_addr, 0);
                let join_bb = self.alloc_block();
                for v in variants {
                    let fields_with_ty: Vec<_> = v
                        .fields
                        .iter()
                        .map(|f| {
                            let f_ty = peeled.and_then(|p| {
                                resolve_variant_field_ty(self.mir_ctx, p, v.def, f.name, &self.name)
                                    .ok()
                                    .flatten()
                            });
                            (f, f_ty)
                        })
                        .collect();
                    if !fields_with_ty
                        .iter()
                        .any(|(f, ft)| self.field_needs_op(op, &f.repr, *ft))
                    {
                        continue;
                    }
                    let exp = self.emit_const(&mut cursor.insts, Constant::I32(v.tag));
                    let m = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, exp);
                    let (hit_bb, next_bb) = (self.alloc_block(), self.alloc_block());
                    self.finish_branch(cursor, completed, m, hit_bb, vec![], next_bb);
                    cursor.cur_bb_id = hit_bb;
                    for (f, ft) in fields_with_ty {
                        self.emit_graph_field(
                            op, base_addr, f.offset, &f.repr, ft, memo_slot, cursor, completed,
                        )?;
                    }
                    self.finish_jump(cursor, completed, join_bb, vec![]);
                    cursor.cur_bb_id = next_bb;
                }
                self.finish_jump(cursor, completed, join_bb, vec![]);
                cursor.cur_bb_id = join_bb;
                Ok(())
            }
            AggregateLayoutKind::Union {
                payload_offset,
                members,
            } => {
                let tag = self.load_i32_tag(&mut cursor.insts, base_addr, 0);
                let join_bb = self.alloc_block();
                for m in members {
                    if !self.field_needs_op(op, &m.repr, m.ty) {
                        continue;
                    }
                    let exp = self.emit_const(&mut cursor.insts, Constant::I32(m.tag));
                    let eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, exp);
                    let (hit_bb, next_bb) = (self.alloc_block(), self.alloc_block());
                    self.finish_branch(cursor, completed, eq, hit_bb, vec![], next_bb);
                    cursor.cur_bb_id = hit_bb;
                    self.emit_graph_field(
                        op,
                        base_addr,
                        *payload_offset,
                        &m.repr,
                        m.ty,
                        memo_slot,
                        cursor,
                        completed,
                    )?;
                    self.finish_jump(cursor, completed, join_bb, vec![]);
                    cursor.cur_bb_id = next_bb;
                }
                self.finish_jump(cursor, completed, join_bb, vec![]);
                cursor.cur_bb_id = join_bb;
                Ok(())
            }
        }
    }
}

/// Build a cached LIR helper function for memoized deep copy
/// `(arena: Ptr, src: Ptr, memo_slot: Ptr) -> Ptr` or memoized arena promotion
/// `(arena: Ptr, child: Ptr, src: Ptr, memo_slot: Ptr) -> Ptr`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_deep_copy_helper(
    entry: DeepCopyEntry,
    aux: &mut crate::structural_eq_helper::AuxFuncs,
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    fn_map: &HashMap<MirFunctionId, crate::FnSigInfo>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    closure_envs: &HashMap<MirClosureEnvironmentId, &MirClosureEnvironment>,
    channel_handles: &HashSet<TypeId>,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    data: &mut DataTable,
    imports: &mut ImportTable,
    config: crate::LowerConfig,
) -> Result<Function, LowerError> {
    let prefix = if entry.key.is_promote {
        "promote"
    } else {
        "deep_copy"
    };
    let tag = if entry.key.is_enum { "e" } else { "s" };
    let name = format!(
        "__faber_{prefix}_{tag}{}_{}",
        entry.key.def.0, entry.func_id.0
    );
    let kind = if entry.key.is_enum {
        HandleKind::BoxedEnum(entry.key.def)
    } else {
        HandleKind::BoxedStruct(entry.key.def)
    };
    let layout = unbox_nominal_for_ty(mir_ctx, kind, entry.key.opt_ty, &name, channel_handles)?;
    let with_arena = entry.key.is_promote || config.thread_arena;
    let mut params = Vec::with_capacity(4);
    let mut next_p = 0u32;
    let arena_val = with_arena.then(|| {
        let v = ValId(next_p);
        next_p += 1;
        params.push(Ty::Ptr);
        v
    });
    let graph_op = if entry.key.is_promote {
        let child = ValId(next_p);
        next_p += 1;
        params.push(Ty::Ptr);
        GraphOp::Promote { child }
    } else {
        GraphOp::DeepCopy
    };
    let src_param = ValId(next_p);
    let memo_slot_param = ValId(next_p + 1);
    let first_val = next_p + 2;
    params.extend([Ty::Ptr, Ty::Ptr]);
    let entry_params: Vec<(ValId, Ty)> = params
        .iter()
        .enumerate()
        .map(|(i, &ty)| (ValId(u32::try_from(i).unwrap_or(0)), ty))
        .collect();
    let mut lowerer = FnLowerer {
        name: name.clone(),
        mir_ctx,
        types,
        fn_map,
        def_index,
        closure_envs,
        aux,
        lifecycle: crate::lifecycle::LifecycleState::default(),
        lifecycle_has_error: false,
        lifecycle_err_reg_ty: None,
        ret_repr: ValueRepr::Handle(kind),
        err_repr: None,
        err_ty: None,
        err_out: false,
        is_generator: false,
        thread_arena: with_arena,
        inline_host_rt: config.inline_host_rt,
        channel_handles,
        handler_targets,
        handler_routes,
        channel_handlers: HashMap::new(),
        cur_channel_site: None,
        interner: None,
        data,
        imports,
        arena_val,
        ret_out_ptr: None,
        err_ptr: None,
        mut_ref_out_slots: Vec::new(),
        next_val: first_val,
        next_block: 1,
        slots: Vec::new(),
        local_storage: HashMap::new(),
        local_tys: HashMap::new(),
        temp_storage: HashMap::new(),
        temp_tys: HashMap::new(),
        wrapping_temps: HashMap::new(),
        proven_int_ranges: None,
        record_field_orders: HashMap::new(),
        val_reprs: HashMap::new(),
        block_val_tys: HashMap::new(),
        block_map: HashMap::new(),
        extra_blocks: Vec::new(),
        known_variants: HashMap::new(),
    };
    let mut completed = Vec::new();
    let mut cursor = BlockCursor {
        cur_bb_id: BlockId(0),
        cur_bb_params: entry_params,
        insts: Vec::new(),
        block_vals: HashMap::new(),
    };
    let null_ptr = lowerer.emit_const(&mut cursor.insts, Constant::NullPtr);
    let is_null = lowerer.emit_cmp(&mut cursor.insts, CmpOp::Eq, src_param, null_ptr);
    let (non_null_bb, null_bb) = (lowerer.alloc_block(), lowerer.alloc_block());
    lowerer.finish_branch(
        &mut cursor,
        &mut completed,
        is_null,
        null_bb,
        vec![],
        non_null_bb,
    );
    completed.push(Block {
        id: null_bb,
        hint: BlockHint::Cold,
        params: vec![],
        insts: vec![],
        term: Term::Return {
            vals: vec![null_ptr],
        },
    });
    cursor.cur_bb_id = non_null_bb;
    let (key, merge_bb, merged) =
        lowerer.memo_lookup_or_miss(src_param, memo_slot_param, &mut cursor, &mut completed);
    let dst = lowerer.emit_arena_alloc(&mut cursor.insts, layout.size.max(1), layout.align.max(1));
    lowerer.memo_store(&mut cursor.insts, memo_slot_param, key, dst);
    lowerer.emit_mem_copy(&mut cursor.insts, dst, src_param, layout.size);
    lowerer.emit_graph_physical(
        graph_op,
        dst,
        entry.key.opt_ty,
        &layout,
        memo_slot_param,
        &mut cursor,
        &mut completed,
    )?;
    lowerer.finish_jump(&mut cursor, &mut completed, merge_bb, vec![dst]);
    completed.push(Block {
        id: merge_bb,
        hint: BlockHint::Normal,
        params: vec![(merged, Ty::Ptr)],
        insts: vec![],
        term: Term::Return { vals: vec![merged] },
    });
    completed.extend(lowerer.extra_blocks);
    Ok(Function {
        id: entry.func_id,
        name,
        sig: Sig {
            params,
            rets: vec![Ty::Ptr],
            cc: radix_lir::CallConv::FaberFast,
        },
        section: None,
        slots: lowerer.slots,
        blocks: completed,
    })
}

#[cfg(test)]
#[path = "deep_copy_test.rs"]
mod tests;
