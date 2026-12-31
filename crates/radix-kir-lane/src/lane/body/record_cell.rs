//! Read-only packable record-element tensor views (`tensor<Struct, [...]>`):
//! byte layout validation, element/array bounds checks, and per-field
//! little-endian decodes through `Expr::PackedLoad`.
//!
//! A record-element tensor parameter is projected as a packed byte buffer
//! (`ElemType::Packed(Packed { bits: 8, block: 1 })`, `Access::Read`). Every
//! field read — directly via `tensor[[row]].field` or `tensor[[row]].arr[k]`,
//! or through a bound record view `let b ← tensor[[row]]` — computes the byte
//! offset `row * stride + field.offset + elem * elem.size_bytes()` and decodes
//! the field from unaligned little-endian `PackedLoad` reads. Non-packable
//! structs, `mut` record-element tensors, nested record fields, and unsupported
//! scalar field types stay refused by name.

use super::{Body, Carrier, Slot, Val, convert, convert_with, int_const, uint_const};
use crate::LowerError;
use crate::lane::types::{impossible, internal, not_yet, resolve, resolve_id};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, CompareOp, FloatBits, StorePolicy};
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, FAULT_FATAL_BOUNDS, Place, ScalarType, Stmt, VarId};
use radix_lexer::Symbol;
use radix_mir::{
    MirConstant, MirDeviceViewElement, MirFunction, MirOperand, MirPlace, MirPlaceBase,
    MirProjection, MirScalarLayout, MirStatementKind, MirType, MirValidationContext, MirValue,
    MirValueKind,
};
use radix_types::{IndexExpr, Type};

/// A scalar leaf inside a packable record-element tensor cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RecordScalarKind {
    F16,
    Bf16,
    F32,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    D64,
}

impl RecordScalarKind {
    fn from_mir_scalar(layout: MirScalarLayout) -> Option<Self> {
        Some(match layout {
            MirScalarLayout::F16 => Self::F16,
            MirScalarLayout::Bf16 => Self::Bf16,
            MirScalarLayout::F32 => Self::F32,
            MirScalarLayout::I8 => Self::I8,
            MirScalarLayout::U8 => Self::U8,
            MirScalarLayout::I16 => Self::I16,
            MirScalarLayout::U16 => Self::U16,
            MirScalarLayout::I32 => Self::I32,
            MirScalarLayout::U32 => Self::U32,
            MirScalarLayout::I64 => Self::I64,
            MirScalarLayout::U64 => Self::U64,
            MirScalarLayout::D64 => Self::D64,
            MirScalarLayout::F64
            | MirScalarLayout::Bool
            | MirScalarLayout::I128
            | MirScalarLayout::U128
            | MirScalarLayout::Magnus
            | MirScalarLayout::WideLimbs
            | MirScalarLayout::Rational => return None,
        })
    }

    const fn size_bytes(self) -> u64 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 | Self::D64 => 8,
        }
    }

    const fn carrier(self) -> Carrier {
        match self {
            Self::F16 | Self::Bf16 | Self::F32 => Carrier::F32,
            Self::I8 | Self::U8 | Self::I16 | Self::U16 | Self::I32 | Self::U32 | Self::I64 => {
                Carrier::Int
            }
            Self::U64 => Carrier::UInt,
            Self::D64 => Carrier::D64,
        }
    }

    const fn needs_float_from_bits(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16)
    }

    const fn needs_int64(self) -> bool {
        matches!(self, Self::I64 | Self::U64 | Self::D64)
    }
}

/// The shape of one field inside a packed record cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RecordCellFieldKind {
    Scalar(RecordScalarKind),
    BoundedArray {
        elem: RecordScalarKind,
        capacity: u64,
    },
    Vector {
        elem: RecordScalarKind,
        width: u8,
    },
}

impl RecordCellFieldKind {
    const fn elem_scalar(self) -> RecordScalarKind {
        match self {
            Self::Scalar(scalar)
            | Self::BoundedArray { elem: scalar, .. }
            | Self::Vector { elem: scalar, .. } => scalar,
        }
    }
}

/// One resolved field of a packable record tensor element.
#[derive(Debug, Clone)]
pub(super) struct RecordCellField {
    pub(super) symbol: Symbol,
    pub(super) name: String,
    pub(super) offset: u64,
    pub(super) kind: RecordCellFieldKind,
}

/// Resolved byte layout of a read-only `tensor<Struct, [...]>` buffer element.
#[derive(Debug, Clone)]
pub(crate) struct RecordTensor {
    pub(crate) stride: u64,
    pub(in super::super) base_align: u32,
    pub(super) fields: Vec<RecordCellField>,
}

impl RecordTensor {
    pub(in super::super) fn needs_float_from_bits(&self) -> bool {
        self.fields
            .iter()
            .any(|field| field.kind.elem_scalar().needs_float_from_bits())
    }

    pub(in super::super) fn needs_int64(&self) -> bool {
        self.fields
            .iter()
            .any(|field| field.kind.elem_scalar().needs_int64())
    }

    fn field_alignment(&self, offset: u64, elem_bytes: Option<u64>) -> u32 {
        // Trailing zeroes of the OR give the power-of-two gcd. Zero terms
        // impose no additional limit, including the absent element index.
        let combined = u64::from(self.base_align) | self.stride | offset | elem_bytes.unwrap_or(0);
        1u32 << combined.trailing_zeros().min(2)
    }

    fn field(&self, symbol: Symbol) -> Option<&RecordCellField> {
        self.fields.iter().find(|field| field.symbol == symbol)
    }
}

/// A local or temporary bound to one element (`row`) of a `RecordTensor`
/// parameter (such as `for from blocks at [i] thread lane let b`, or
/// `let Block b ← blocks[[row]]`).
#[derive(Debug, Clone)]
pub(super) struct RecordView {
    pub(super) buffer_name: String,
    pub(super) record: RecordTensor,
    pub(super) row: Val,
    pub(super) row_var: Option<VarId>,
    pub(super) in_domain: bool,
}

/// Whether `ty` is a storage-only 16-bit float (`f16` or `bf16`).
pub(super) fn is_storage_float(types: &radix_types::TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(resolve(types, ty)),
        Type::SizedNumeric(
            radix_types::Primitive::Float,
            radix_types::NumericWidth::F16 | radix_types::NumericWidth::BF16
        )
    )
}

/// Resolve `element` as a packable record-element layout; `Ok(None)` when
/// `element` is not a nominal record (`Type::Struct`).
///
/// # Errors
/// [`LowerError::Unsupported`] naming why a record element cannot be packed
/// or decoded.
pub(in super::super) fn record_tensor(
    context: &MirValidationContext<'_>,
    element: MirType,
) -> Result<Option<RecordTensor>, LowerError> {
    let types = context.types.as_table();
    let Type::Struct(def) = types.get(resolve(types, element)) else {
        return Ok(None);
    };
    let layout = radix_mir::resolve_struct_layout(element, context).map_err(|refusal| {
        impossible(format!("a non-packable record tensor element: {refusal}"))
    })?;
    if layout.size == 0 {
        return Err(impossible("an empty record tensor element"));
    }
    i64::try_from(layout.size).map_err(|_| impossible("a record tensor element past 64 bits"))?;
    let struct_fields = context
        .struct_fields
        .get(def)
        .ok_or_else(|| internal("a record whose fields are unknown"))?;
    let interner = context.interner.as_interner();
    let mut fields = Vec::with_capacity(layout.fields.len());
    for field in layout.fields {
        let field_name = interner
            .map(|i| i.resolve(field.name).to_owned())
            .unwrap_or_else(|| format!("{:?}", field.name));
        let field_ty = *struct_fields
            .get(&field.name)
            .ok_or_else(|| internal("a record field the record does not declare"))?;
        let resolved_field_ty = types.get(resolve(types, field_ty));
        let kind = match resolved_field_ty {
            Type::BoundedArray {
                element: elem_id,
                capacity,
            } => {
                let IndexExpr::Literal(cap) = types.get_index(*capacity) else {
                    return Err(impossible(format!(
                        "a record tensor fixed-array field `{field_name}` with non-literal capacity"
                    )));
                };
                if *cap == 0 {
                    return Err(impossible(format!(
                        "a record tensor fixed-array field `{field_name}` of zero capacity"
                    )));
                }
                let MirDeviceViewElement::Scalar(scalar) = field.element else {
                    return Err(impossible(format!(
                        "a record tensor fixed-array field `{field_name}` with non-scalar elements"
                    )));
                };
                let elem = RecordScalarKind::from_mir_scalar(scalar).ok_or_else(|| {
                    impossible(format!(
                        "a record tensor fixed-array field `{field_name}` of unsupported scalar {scalar:?}"
                    ))
                })?;
                if types.get(resolve_id(types, *elem_id))
                    == &Type::Primitive(radix_types::Primitive::Bool)
                {
                    return Err(impossible(format!(
                        "a record tensor fixed-array field `{field_name}` of unsupported scalar Bool"
                    )));
                }
                if u64::from(field.size) != cap.saturating_mul(elem.size_bytes())
                    || u64::from(field.offset).checked_add(u64::from(field.size))
                        > Some(u64::from(layout.size))
                {
                    return Err(internal(
                        "a record fixed-array field outside its struct layout",
                    ));
                }
                RecordCellFieldKind::BoundedArray {
                    elem,
                    capacity: *cap,
                }
            }
            Type::Vector(_, _) => {
                let MirDeviceViewElement::Vector(vec_layout) = field.element else {
                    return Err(impossible(format!(
                        "a record tensor vector field `{field_name}` with non-vector layout"
                    )));
                };
                let elem = RecordScalarKind::from_mir_scalar(vec_layout.element).ok_or_else(|| {
                    impossible(format!(
                        "a record tensor vector field `{field_name}` of unsupported scalar {:?}",
                        vec_layout.element
                    ))
                })?;
                if !matches!(vec_layout.width, 2 | 4) {
                    return Err(impossible(format!(
                        "a record tensor vector field `{field_name}` of unsupported width {}",
                        vec_layout.width
                    )));
                }
                if u64::from(field.size)
                    != u64::from(vec_layout.width).saturating_mul(elem.size_bytes())
                    || u64::from(field.offset).checked_add(u64::from(field.size))
                        > Some(u64::from(layout.size))
                {
                    return Err(internal("a record vector field outside its struct layout"));
                }
                RecordCellFieldKind::Vector {
                    elem,
                    width: vec_layout.width,
                }
            }
            _ => match field.element {
                MirDeviceViewElement::Scalar(scalar) => {
                    let elem = RecordScalarKind::from_mir_scalar(scalar).ok_or_else(|| {
                        impossible(format!(
                            "a record tensor field `{field_name}` of unsupported scalar {scalar:?}"
                        ))
                    })?;
                    if u64::from(field.size) != elem.size_bytes()
                        || u64::from(field.offset).checked_add(u64::from(field.size))
                            > Some(u64::from(layout.size))
                    {
                        return Err(internal("a record scalar field outside its struct layout"));
                    }
                    RecordCellFieldKind::Scalar(elem)
                }
                MirDeviceViewElement::Record(_) => {
                    return Err(impossible(format!(
                        "a nested record field `{field_name}` in a record-element tensor"
                    )));
                }
                other => {
                    return Err(impossible(format!(
                        "a record tensor field `{field_name}` of unsupported layout {other:?}"
                    )));
                }
            },
        };
        fields.push(RecordCellField {
            symbol: field.name,
            name: field_name,
            offset: u64::from(field.offset),
            kind,
        });
    }
    Ok(Some(RecordTensor {
        stride: u64::from(layout.size),
        base_align: 1,
        fields,
    }))
}

/// Which bounded index within a fixed-size array or vector field was selected.
enum FieldElemIndex {
    Const(u64),
    Dynamic {
        value: Val,
        proven: bool,
        unsigned: Option<Val>,
    },
}

fn slot_matches(place: &MirPlace, target: Slot) -> bool {
    if !place.projections.is_empty() {
        return false;
    }
    match (&place.base, target) {
        (MirPlaceBase::Local(l), Slot::Local(tl)) => *l == tl,
        (MirPlaceBase::Temp(t), Slot::Temp(tt)) => *t == tt,
        _ => false,
    }
}

fn count_slot_assignments(function: &MirFunction, target: Slot) -> usize {
    let mut count = 0;
    for block in &function.blocks {
        for stmt in &block.statements {
            let dst = match &stmt.kind {
                MirStatementKind::Assign { place, .. }
                | MirStatementKind::Construct {
                    destination: place, ..
                } => Some(place),
                MirStatementKind::RuntimeCall { destination, .. }
                | MirStatementKind::Call { destination, .. } => destination.as_ref(),
            };
            if dst.is_some_and(|place| slot_matches(place, target)) {
                count += 1;
            }
        }
    }
    count
}

impl Body<'_> {
    /// Ensure a projection-free `f16`/`bf16` slot has a `Carrier::F32` slot
    /// allocated when copying an already-storage-float operand into it.
    pub(super) fn prepare_storage_float_slot(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
    ) -> Result<(), LowerError> {
        if !place.projections.is_empty() || !matches!(value.kind, MirValueKind::Operand(_)) {
            return Ok(());
        }
        let (slot, dst_ty) = self.slot_of(place)?;
        if !is_storage_float(self.types(), dst_ty) || !is_storage_float(self.types(), value.ty) {
            return Ok(());
        }
        if !self.scalars.slots.contains_key(&slot) {
            let var = self.declare_var(Carrier::F32);
            self.scalars.slots.insert(slot, (var, Carrier::F32));
        }
        Ok(())
    }

    /// Whether `place` targets a slot already bound as a `RecordView`.
    pub(super) fn has_record_view(&self, place: &MirPlace) -> bool {
        self.slot_of(place)
            .is_ok_and(|(slot, _)| self.records.views.contains_key(&slot))
    }

    /// Assign a record-tensor cell view (`blocks[[row]]` or another
    /// `RecordView` slot) to `place`. Returns `Ok(true)` if handled.
    pub(super) fn assign_record_view(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
    ) -> Result<bool, LowerError> {
        let MirValueKind::Operand(source) = &value.kind else {
            return Ok(false);
        };
        let source_place = match source {
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            MirOperand::Place(place) => place.clone(),
            _ => return Ok(false),
        };
        if let Some((buffer, projections)) = self.bindings().buffer_for_place(&source_place)
            && let Some(record) = buffer.record.clone()
        {
            let buffer = buffer.clone();
            if !place.projections.is_empty() {
                return Err(not_yet(
                    "a record tensor element stored through a place projection",
                ));
            }
            let [projection] = projections else {
                return Err(not_yet(
                    "a record tensor read through more than one projection",
                ));
            };
            let (dst_slot, _) = self.slot_of(place)?;
            if self.records.leaves.keys().any(|key| key.slot == dst_slot) {
                return Err(not_yet(
                    "a record local holding both a tensor cell view and a local record",
                ));
            }
            let in_domain =
                projection.is_proven_index() || self.bindings().policy.bounds.emits_checks();
            let index = self.index_of(&buffer, projection)?;
            let row = self.bind_row_i64(index)?;
            self.install_record_view(dst_slot, buffer.name, record, row, in_domain)?;
            return Ok(true);
        }
        if let Ok((src_slot, _)) = self.slot_of(&source_place)
            && let Some(src_view) = self.records.views.get(&src_slot).cloned()
        {
            if !source_place.projections.is_empty() {
                return Err(not_yet("a nested record field of a record tensor view"));
            }
            if !place.projections.is_empty() {
                return Err(not_yet(
                    "a record tensor view stored through a place projection",
                ));
            }
            let (dst_slot, _) = self.slot_of(place)?;
            if self.records.leaves.keys().any(|key| key.slot == dst_slot) {
                return Err(not_yet(
                    "a record local holding both a tensor cell view and a local record",
                ));
            }
            // Snapshot mutable/reassigned sources at the copy point so a later
            // reassignment of the source never mutates this view.
            let row = if src_view.row_var.is_some() {
                let snap = self.fresh();
                self.push(Stmt::Let {
                    var: snap,
                    value: src_view.row.expr.clone(),
                });
                Val {
                    expr: Expr::Var(snap),
                    carrier: Carrier::Int,
                }
            } else {
                src_view.row.clone()
            };
            self.install_record_view(
                dst_slot,
                src_view.buffer_name,
                src_view.record,
                row,
                src_view.in_domain,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    fn bind_row_i64(&mut self, index: Val) -> Result<Val, LowerError> {
        let expr = if index.carrier == Carrier::UInt {
            convert(index.expr, ScalarType::I64)
        } else {
            self.coerce_with(index, Carrier::Int, StorePolicy::Plain)?
        };
        Ok(self.bind(Val {
            expr,
            carrier: Carrier::Int,
        }))
    }

    fn install_record_view(
        &mut self,
        slot: Slot,
        buffer_name: String,
        record: RecordTensor,
        row: Val,
        in_domain: bool,
    ) -> Result<(), LowerError> {
        let multi = count_slot_assignments(self.function(), slot) > 1;
        if let Some(existing) = self.records.views.get_mut(&slot) {
            if existing.buffer_name != buffer_name {
                return Err(not_yet("a record local assigned from more than one tensor"));
            }
            let Some(var) = existing.row_var else {
                return Err(internal(
                    "a single-assignment record view assigned more than once",
                ));
            };
            existing.in_domain = existing.in_domain && in_domain;
            self.push(Stmt::Assign {
                var,
                value: row.expr,
            });
            return Ok(());
        }
        if multi {
            let var = self.declare_var(Carrier::Int);
            self.push(Stmt::Assign {
                var,
                value: row.expr,
            });
            self.records.views.insert(
                slot,
                RecordView {
                    buffer_name,
                    record,
                    row: Val {
                        expr: Expr::Var(var),
                        carrier: Carrier::Int,
                    },
                    row_var: Some(var),
                    in_domain,
                },
            );
        } else {
            self.records.views.insert(
                slot,
                RecordView {
                    buffer_name,
                    record,
                    row,
                    row_var: None,
                    in_domain,
                },
            );
        }
        Ok(())
    }

    /// Read a scalar field or fixed-array/vector element from a record-element
    /// tensor buffer (`blocks[[row]].field` / `blocks[[row]].arr[k]`) or a
    /// bound `RecordView` (`b.field` / `b.arr[k]`). Returns `Ok(None)` when
    /// `place` does not address a record-element tensor cell.
    pub(super) fn read_record_cell_place(
        &mut self,
        place: &MirPlace,
    ) -> Result<Option<Val>, LowerError> {
        if let Some((buffer, projections)) = self.bindings().buffer_for_place(place)
            && let Some(record) = buffer.record.clone()
        {
            let buffer = buffer.clone();
            let Some((row_proj, rest)) = projections.split_first() else {
                return Err(not_yet("a record tensor used as a value"));
            };
            let [MirProjection::Field(field_sym), elem_rest @ ..] = rest else {
                if rest.is_empty() {
                    return Err(not_yet("a record tensor element used as a scalar value"));
                }
                return Err(not_yet("a read through a projection of a record tensor"));
            };
            let in_domain =
                row_proj.is_proven_index() || self.bindings().policy.bounds.emits_checks();
            let index = self.index_of(&buffer, row_proj)?;
            let row = self.bind_row_i64(index)?;
            return self
                .read_record_cell_field(
                    &buffer.name,
                    &record,
                    &row,
                    in_domain,
                    *field_sym,
                    elem_rest,
                )
                .map(Some);
        }
        if place.projections.is_empty() {
            if let Ok((slot, _)) = self.slot_of(place)
                && self.records.views.contains_key(&slot)
            {
                return Err(not_yet("a record tensor view used as a scalar value"));
            }
            return Ok(None);
        }
        if let Ok((slot, _)) = self.slot_of(place)
            && let Some(view) = self.records.views.get(&slot).cloned()
        {
            let [MirProjection::Field(field_sym), elem_rest @ ..] = place.projections.as_slice()
            else {
                return Err(not_yet(
                    "a read through a projection of a record tensor view",
                ));
            };
            return self
                .read_record_cell_field(
                    &view.buffer_name,
                    &view.record,
                    &view.row,
                    view.in_domain,
                    *field_sym,
                    elem_rest,
                )
                .map(Some);
        }
        Ok(None)
    }

    /// Read all lanes of a vector field on a record-element tensor buffer or
    /// `RecordView`. Returns `Ok(None)` when `place` does not name such a field.
    pub(super) fn read_record_cell_vector(
        &mut self,
        place: &MirPlace,
    ) -> Result<Option<Vec<Val>>, LowerError> {
        let (buffer_name, record, row, in_domain, field_sym) = if let Some((buffer, projections)) =
            self.bindings().buffer_for_place(place)
            && let Some(record) = buffer.record.clone()
        {
            let buffer = buffer.clone();
            let [row_proj, MirProjection::Field(field_sym)] = projections else {
                return Ok(None);
            };
            let in_domain =
                row_proj.is_proven_index() || self.bindings().policy.bounds.emits_checks();
            let index = self.index_of(&buffer, row_proj)?;
            let row = self.bind_row_i64(index)?;
            (buffer.name, record, row, in_domain, *field_sym)
        } else if let Ok((slot, _)) = self.slot_of(place)
            && let Some(view) = self.records.views.get(&slot).cloned()
        {
            let [MirProjection::Field(field_sym)] = place.projections.as_slice() else {
                return Ok(None);
            };
            (
                view.buffer_name,
                view.record,
                view.row,
                view.in_domain,
                *field_sym,
            )
        } else {
            return Ok(None);
        };
        let field = record
            .field(field_sym)
            .ok_or_else(|| internal("a field the record layout does not declare"))?;
        let RecordCellFieldKind::Vector { elem, width } = field.kind else {
            return Ok(None);
        };
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let offset = self.record_cell_byte_offset(
                &row,
                record.stride,
                field.offset,
                Some((int_const(i64::from(lane)), elem.size_bytes())),
                in_domain,
            )?;
            let val = self.decode_record_scalar(
                &buffer_name,
                offset,
                elem,
                in_domain,
                record.field_alignment(field.offset, Some(elem.size_bytes())),
            );
            lanes.push(self.bind(val));
        }
        Ok(Some(lanes))
    }

    fn read_record_cell_field(
        &mut self,
        buffer_name: &str,
        record: &RecordTensor,
        row: &Val,
        in_domain: bool,
        field_sym: Symbol,
        elem_rest: &[MirProjection],
    ) -> Result<Val, LowerError> {
        let field = record
            .field(field_sym)
            .ok_or_else(|| internal("a field the record layout does not declare"))?;
        match field.kind {
            RecordCellFieldKind::Scalar(scalar) => {
                if !elem_rest.is_empty() {
                    return Err(not_yet(format!(
                        "a projection past scalar record field `{}`",
                        field.name
                    )));
                }
                let offset = self.record_cell_byte_offset(
                    row,
                    record.stride,
                    field.offset,
                    None,
                    in_domain,
                )?;
                Ok(self.decode_record_scalar(
                    buffer_name,
                    offset,
                    scalar,
                    in_domain,
                    record.field_alignment(field.offset, None),
                ))
            }
            RecordCellFieldKind::BoundedArray { elem, capacity } => {
                let [index_proj] = elem_rest else {
                    if elem_rest.is_empty() {
                        return Err(not_yet(format!(
                            "fixed-array record field `{}` used as a whole value",
                            field.name
                        )));
                    }
                    return Err(not_yet(format!(
                        "a nested projection on fixed-array record field `{}`",
                        field.name
                    )));
                };
                let (idx_expr, arr_in_domain) =
                    self.record_cell_elem_index(index_proj, capacity)?;
                let use_wrap = in_domain && arr_in_domain;
                let offset = self.record_cell_byte_offset(
                    row,
                    record.stride,
                    field.offset,
                    Some((idx_expr, elem.size_bytes())),
                    use_wrap,
                )?;
                Ok(self.decode_record_scalar(
                    buffer_name,
                    offset,
                    elem,
                    use_wrap,
                    record.field_alignment(field.offset, Some(elem.size_bytes())),
                ))
            }
            RecordCellFieldKind::Vector { elem, width } => {
                let [index_proj] = elem_rest else {
                    if elem_rest.is_empty() {
                        return Err(not_yet(format!(
                            "vector record field `{}` used as a scalar value",
                            field.name
                        )));
                    }
                    return Err(not_yet(format!(
                        "a nested projection on vector record field `{}`",
                        field.name
                    )));
                };
                let (idx_expr, lane_in_domain) =
                    self.record_cell_elem_index(index_proj, u64::from(width))?;
                let use_wrap = in_domain && lane_in_domain;
                let offset = self.record_cell_byte_offset(
                    row,
                    record.stride,
                    field.offset,
                    Some((idx_expr, elem.size_bytes())),
                    use_wrap,
                )?;
                Ok(self.decode_record_scalar(
                    buffer_name,
                    offset,
                    elem,
                    use_wrap,
                    record.field_alignment(field.offset, Some(elem.size_bytes())),
                ))
            }
        }
    }

    fn record_cell_elem_index(
        &mut self,
        projection: &MirProjection,
        capacity: u64,
    ) -> Result<(Expr, bool), LowerError> {
        let sel = match projection {
            MirProjection::VectorLane(lane) => FieldElemIndex::Const(u64::from(*lane)),
            MirProjection::Index(op) | MirProjection::ProvenIndex(op) => {
                let proven = projection.is_proven_index();
                if let MirOperand::Constant(MirConstant::Int(v)) = op
                    && *v >= 0
                    && u64::try_from(*v).is_ok_and(|u| u < capacity)
                {
                    FieldElemIndex::Const(u64::try_from(*v).unwrap_or(0))
                } else if let MirOperand::Constant(MirConstant::UInt(v)) = op
                    && *v < capacity
                {
                    FieldElemIndex::Const(*v)
                } else {
                    let value = self.operand(op, Some(Carrier::Int))?;
                    if !value.carrier.is_int() {
                        return Err(internal("a record array index that is not an integer"));
                    }
                    if value.carrier == Carrier::UInt {
                        let unsigned = self.bind(value);
                        let signed = Val {
                            expr: convert(unsigned.expr.clone(), ScalarType::I64),
                            carrier: Carrier::Int,
                        };
                        FieldElemIndex::Dynamic {
                            value: signed,
                            proven,
                            unsigned: Some(unsigned),
                        }
                    } else {
                        let signed = self.coerce_with(value, Carrier::Int, StorePolicy::Plain)?;
                        let signed = self.bind(Val {
                            expr: signed,
                            carrier: Carrier::Int,
                        });
                        FieldElemIndex::Dynamic {
                            value: signed,
                            proven,
                            unsigned: None,
                        }
                    }
                }
            }
            _ => {
                return Err(not_yet(
                    "a record field projection that is not an index or lane",
                ));
            }
        };
        let checked = self.check_record_elem_bounds(&sel, capacity)?;
        let expr = match sel {
            FieldElemIndex::Const(v) => int_const(
                i64::try_from(v).map_err(|_| impossible("a record array index past 64 bits"))?,
            ),
            FieldElemIndex::Dynamic { value, .. } => value.expr,
        };
        Ok((expr, checked))
    }

    fn check_record_elem_bounds(
        &mut self,
        sel: &FieldElemIndex,
        capacity: u64,
    ) -> Result<bool, LowerError> {
        let FieldElemIndex::Dynamic {
            value,
            proven,
            unsigned,
        } = sel
        else {
            return Ok(true);
        };
        if *proven {
            return Ok(true);
        }
        if self.bindings().policy.bounds.is_unchecked() {
            return Ok(false);
        }
        if let Some(unsigned) = unsigned {
            let detail = self
                .bindings()
                .policy
                .bounds
                .has_body_counts()
                .then(|| unsigned.expr.clone());
            self.fault_with(
                Expr::compare(CompareOp::Ge, unsigned.expr.clone(), uint_const(capacity)),
                FAULT_FATAL_BOUNDS,
                detail,
            );
            return Ok(true);
        }
        let cap_i64 = i64::try_from(capacity)
            .map_err(|_| impossible("a record array capacity past 64 bits"))?;
        let detail = self
            .bindings()
            .policy
            .bounds
            .has_body_counts()
            .then(|| value.expr.clone());
        self.fault_with(
            Expr::compare(CompareOp::Lt, value.expr.clone(), int_const(0)),
            FAULT_FATAL_BOUNDS,
            detail.clone(),
        );
        self.fault_with(
            Expr::compare(CompareOp::Ge, value.expr.clone(), int_const(cap_i64)),
            FAULT_FATAL_BOUNDS,
            detail,
        );
        Ok(true)
    }

    fn record_cell_byte_offset(
        &self,
        row: &Val,
        stride: u64,
        field_offset: u64,
        element: Option<(Expr, u64)>,
        in_domain: bool,
    ) -> Result<Expr, LowerError> {
        let stride_i64 =
            i64::try_from(stride).map_err(|_| impossible("a record tensor stride past 64 bits"))?;
        let field_i64 = i64::try_from(field_offset)
            .map_err(|_| impossible("a record tensor field offset past 64 bits"))?;
        let mul = |a: Expr, b: Expr| {
            if in_domain {
                Expr::arith(ArithOp::WrapMul, a, b)
            } else {
                expr::mul(a, b)
            }
        };
        let add = |a: Expr, b: Expr| {
            if in_domain {
                Expr::arith(ArithOp::WrapAdd, a, b)
            } else {
                expr::add(a, b)
            }
        };
        let mut offset = if stride_i64 == 1 {
            row.expr.clone()
        } else {
            mul(row.expr.clone(), int_const(stride_i64))
        };
        if field_i64 != 0 {
            offset = add(offset, int_const(field_i64));
        }
        if let Some((elem_idx, elem_bytes)) = element {
            let elem_i64 = i64::try_from(elem_bytes)
                .map_err(|_| impossible("a record field element size past 64 bits"))?;
            let scaled = if elem_i64 == 1 {
                elem_idx
            } else {
                mul(elem_idx, int_const(elem_i64))
            };
            offset = add(offset, scaled);
        }
        Ok(offset)
    }

    fn packed_load(
        buffer_name: &str,
        byte_offset: Expr,
        width: AccessWidth,
        alignment: u32,
    ) -> Expr {
        Expr::PackedLoad {
            from: Place::Buffer {
                param: buffer_name.to_owned(),
                index: Box::new(byte_offset),
            },
            width,
            align: radix_kir::AlignFact::Bytes(alignment.min(width.lanes())),
        }
    }

    fn decode_record_scalar(
        &mut self,
        buffer_name: &str,
        byte_offset: Expr,
        scalar: RecordScalarKind,
        in_domain: bool,
        alignment: u32,
    ) -> Val {
        match scalar {
            RecordScalarKind::F16 => Val {
                expr: Expr::FloatFromBits {
                    bits: Box::new(Self::packed_load(
                        buffer_name,
                        byte_offset,
                        AccessWidth::W2,
                        alignment,
                    )),
                    format: FloatBits::Half,
                },
                carrier: Carrier::F32,
            },
            RecordScalarKind::Bf16 => Val {
                expr: Expr::FloatFromBits {
                    bits: Box::new(Self::packed_load(
                        buffer_name,
                        byte_offset,
                        AccessWidth::W2,
                        alignment,
                    )),
                    format: FloatBits::Brain,
                },
                carrier: Carrier::F32,
            },
            RecordScalarKind::F32 => Val {
                expr: expr::bitcast(
                    Self::packed_load(buffer_name, byte_offset, AccessWidth::W4, alignment),
                    ScalarType::F32,
                ),
                carrier: Carrier::F32,
            },
            RecordScalarKind::U8 => Val {
                expr: convert(
                    Self::packed_load(buffer_name, byte_offset, AccessWidth::W1, alignment),
                    ScalarType::I64,
                ),
                carrier: Carrier::Int,
            },
            RecordScalarKind::U16 => Val {
                expr: convert(
                    Self::packed_load(buffer_name, byte_offset, AccessWidth::W2, alignment),
                    ScalarType::I64,
                ),
                carrier: Carrier::Int,
            },
            RecordScalarKind::U32 => Val {
                expr: convert(
                    Self::packed_load(buffer_name, byte_offset, AccessWidth::W4, alignment),
                    ScalarType::I64,
                ),
                carrier: Carrier::Int,
            },
            RecordScalarKind::I8 => {
                let raw = Self::packed_load(buffer_name, byte_offset, AccessWidth::W1, alignment);
                self.pattern_as_signed(
                    Val {
                        expr: raw,
                        carrier: Carrier::UInt,
                    },
                    8,
                )
            }
            RecordScalarKind::I16 => {
                let raw = Self::packed_load(buffer_name, byte_offset, AccessWidth::W2, alignment);
                self.pattern_as_signed(
                    Val {
                        expr: raw,
                        carrier: Carrier::UInt,
                    },
                    16,
                )
            }
            RecordScalarKind::I32 => {
                let raw = Self::packed_load(buffer_name, byte_offset, AccessWidth::W4, alignment);
                self.pattern_as_signed(
                    Val {
                        expr: raw,
                        carrier: Carrier::UInt,
                    },
                    32,
                )
            }
            RecordScalarKind::U64 | RecordScalarKind::I64 | RecordScalarKind::D64 => {
                let base = self.bind(Val {
                    expr: byte_offset,
                    carrier: Carrier::Int,
                });
                let hi_offset = if in_domain {
                    Expr::arith(ArithOp::WrapAdd, base.expr.clone(), int_const(4))
                } else {
                    expr::add(base.expr.clone(), int_const(4))
                };
                let lo = convert(
                    Self::packed_load(buffer_name, base.expr, AccessWidth::W4, alignment),
                    ScalarType::U64,
                );
                let hi = convert(
                    Self::packed_load(buffer_name, hi_offset, AccessWidth::W4, alignment),
                    ScalarType::U64,
                );
                let hi_shifted = convert_with(
                    Expr::arith(ArithOp::WrapShl, hi, uint_const(32)),
                    ScalarType::U64,
                    StorePolicy::Wrapping,
                );
                let word = Expr::arith(ArithOp::BitOr, lo, hi_shifted);
                if scalar == RecordScalarKind::U64 {
                    Val {
                        expr: word,
                        carrier: Carrier::UInt,
                    }
                } else {
                    let signed = self.pattern_as_signed(
                        Val {
                            expr: word,
                            carrier: Carrier::UInt,
                        },
                        64,
                    );
                    Val {
                        expr: signed.expr,
                        carrier: scalar.carrier(),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "record_cell_alignment_test.rs"]
mod alignment_tests;
