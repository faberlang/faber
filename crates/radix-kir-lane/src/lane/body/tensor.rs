//! Lane-local tensor aggregates (`mut tensor<T, [M]>`) lowered to KIR
//! `PrivateArray`s and `Place::Private` loads and stores.

use super::super::types::{Carrier, Cell, cell, impossible, internal, not_yet, resolve};
use super::{Body, Buffer, Slot, Val, exact, int_const};
use crate::LowerError;
use radix_kir::build::expr;
use radix_kir::ir::{Constant, Rounding, StorePolicy};
use radix_kir::param::AlignFact;
use radix_kir::program::PrivateArray;
use radix_kir::semantics;
use radix_kir::size::Size;
use radix_kir::types::{AccessWidth, Type as KirType};
use radix_kir::{Expr, Place, ScalarType, Stmt};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirConstant,
    MirConversion, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirType, MirUnOp, MirValue,
    MirValueKind,
};
use radix_types::{IndexExpr, Type, TypeTable};

/// A lane-local tensor allocated as a KIR [`PrivateArray`].
#[derive(Debug, Clone)]
pub(in super::super) struct PrivateTensor {
    pub name: String,
    pub cell: Cell,
    pub len: u64,
    pub dims: Vec<u64>,
    pub init_readonly: bool,
}

/// Unmaterialized array/tensor aggregate held by a MIR temporary.
///
/// Replaces four separate `MirTempId` tables (`vacua_tensor_temps`,
/// `const_array_temps`, `const_tensor_temps`, `dead_array_temps`) with one
/// mutually exclusive state per temporary.
#[derive(Debug, Clone)]
pub(super) enum TempAggregate {
    /// Freshly constructed vacua/filled tensor temp before local assignment.
    EmptyTensor { ty: MirType, fill: Option<Val> },
    /// Array aggregate temp holding compile-time scalar constants.
    ConstArray {
        ty: MirType,
        cell: Cell,
        values: Vec<Constant>,
    },
    /// Tensor temp produced from a constant flat array via `TensorFromFlat`.
    ConstTensor { ty: MirType, values: Vec<Constant> },
    /// Literal-capacity bounded-array aggregate temp whose elements are
    /// runtime values: the captured values spill into the destination's
    /// private array at the whole-array assign.
    Operands {
        ty: MirType,
        cell: Cell,
        items: Vec<Val>,
    },
    /// Non-constant array aggregate temp (such as a dead shape list) refused if read.
    DeadArray,
}

/// The element type and shape of a direct tensor type; `None` for anything else.
fn tensor_type_parts(
    types: &TypeTable,
    ty: MirType,
) -> Option<(radix_types::TypeId, radix_types::IndexId)> {
    match types.get(resolve(types, ty)) {
        Type::Tensor(element, shape) => Some((*element, *shape)),
        _ => None,
    }
}

fn zero_expr(carrier: Carrier) -> Expr {
    match carrier {
        Carrier::Int | Carrier::D64 => Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value: 0,
        }),
        Carrier::UInt => Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            value: 0,
        }),
        Carrier::F32 => Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value: 0.0,
        }),
        Carrier::F64 => Expr::Const(Constant::Float {
            ty: ScalarType::F64,
            value: 0.0,
        }),
        Carrier::Bool => Expr::Const(Constant::Bool(false)),
        Carrier::Wide => Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value: 0,
        }),
    }
}

impl<'a> Body<'a> {
    pub(super) fn is_tensor(&self, ty: MirType) -> bool {
        matches!(
            self.types().get(resolve(self.types(), ty)),
            Type::Tensor(_, _)
        )
    }

    /// Resolve a place to the buffer its reads and stores address: a bound
    /// kernel buffer, or the buffer a reshape view aliases (see
    /// [`Self::tensor_reshape_view`]).
    pub(super) fn buffer_for_place<'p>(
        &self,
        place: &'p MirPlace,
    ) -> Option<(Buffer, &'p [MirProjection])> {
        // A view aliases its source buffer whole, so its base resolves with
        // the read's own projections (a view is never a class tensor field).
        let view_base = match place.base {
            MirPlaceBase::Local(local) => Some(Slot::Local(local)),
            MirPlaceBase::Temp(temp) => Some(Slot::Temp(temp)),
        };
        if let Some(buffer) = view_base.and_then(|slot| self.views.get(&slot)) {
            return Some((buffer.clone(), place.projections.as_slice()));
        }
        self.bindings()
            .buffer_for_place(place)
            .map(|(buffer, rest)| (buffer.clone(), rest))
    }

    fn view_destination(&self, destination: &MirPlace) -> Result<Slot, LowerError> {
        let slot = match destination.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        if self.strided_views.contains_key(&slot) {
            return Err(not_yet("a lane-local tensor assigned over a permute view"));
        }
        if self.views.contains_key(&slot) {
            return Err(not_yet("a lane-local tensor assigned over a reshape view"));
        }
        Ok(slot)
    }

    fn view_binding_available(&self, destination: &MirPlace, slot: Slot) -> bool {
        !self.private.tensors.contains_key(&slot)
            && !matches!(destination.base, MirPlaceBase::Temp(temp) if self.consts.temp_aggregates.contains_key(&temp))
            && self.buffer_for_place(destination).is_none()
    }

    /// Bind a statically shaped permutation to its backing buffer.
    pub(super) fn tensor_permute_view(
        &mut self,
        destination: &MirPlace,
        args: &[MirOperand],
        return_ty: MirType,
        map: &radix_mir::MirTensorPermute,
    ) -> Result<(), LowerError> {
        if !destination.projections.is_empty() {
            return Err(not_yet("a permute stored through a projection"));
        }
        let [source] = args else {
            return Err(not_yet("a permute without one source"));
        };
        let slot = self.view_destination(destination)?;
        if !self.view_binding_available(destination, slot) {
            return Err(not_yet("a permute assigned over an existing tensor"));
        }
        let place = match source {
            MirOperand::Place(place) => place.clone(),
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            _ => return Err(not_yet("a permute of a projected or unnamed tensor")),
        };
        let mut base_place = place.clone();
        base_place.projections.clear();
        let Some((buffer, _)) = self.buffer_for_place(&base_place) else {
            return Err(not_yet("a permute of a tensor that is not a kernel buffer"));
        };
        if buffer.record.is_some() || buffer.packed.is_some() || buffer.lanes.is_some() {
            return Err(not_yet("a permute of a packed, record or vector tensor"));
        }
        let source_ty = radix_mir::local_ty::operand_ty(self.function(), source)
            .ok_or_else(|| internal("a permute source with no type"))?;
        let (source_element, source_shape) = tensor_type_parts(self.types(), source_ty)
            .ok_or_else(|| {
                if place.projections.is_empty() {
                    internal("a permute with a non-tensor source")
                } else {
                    not_yet("a permute of an unsupported projected source")
                }
            })?;
        let (result_element, result_shape) = tensor_type_parts(self.types(), return_ty)
            .ok_or_else(|| internal("a permute with a non-tensor result"))?;
        let dims = |shape| {
            radix_mir::figura::i64s_from_literal_index(shape, self.types()).and_then(|dims| {
                dims.into_iter()
                    .map(|d| u64::try_from(d).ok())
                    .collect::<Option<Vec<_>>>()
            })
        };
        let mut source_dims =
            dims(source_shape).ok_or_else(|| not_yet("a permute with dynamic shape"))?;
        let result_dims =
            dims(result_shape).ok_or_else(|| not_yet("a permute with dynamic shape"))?;
        let source_slot = match place.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        let offset = if place.projections.is_empty() {
            0
        } else {
            if self.strided_views.contains_key(&source_slot) {
                return Err(not_yet("a permute of a projection over a strided view"));
            }
            let [projection] = place.projections.as_slice() else {
                return Err(not_yet("a permute of a projected or unnamed tensor"));
            };
            let index = match projection.index_operand() {
                Some(MirOperand::Constant(MirConstant::Int(index))) => u64::try_from(*index).ok(),
                Some(MirOperand::Constant(MirConstant::UInt(index))) => Some(*index),
                _ => return Err(not_yet("a permute of a projected or unnamed tensor")),
            }
            .ok_or_else(|| not_yet("a permute with an invalid leading index"))?;
            if source_dims.is_empty() || index >= source_dims[0] {
                return Err(not_yet("a permute with an invalid leading index"));
            }
            source_dims.remove(0);
            let stride = source_dims
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                .ok_or_else(|| not_yet("a permute with unrepresentable strides"))?;
            index
                .checked_mul(stride)
                .ok_or_else(|| not_yet("a permute with unrepresentable strides"))?
        };
        let source_view = match self.strided_views.get(&source_slot) {
            Some(view) => view.clone(),
            None => radix_mir::MirStridedView::contiguous(source_dims.clone(), offset)
                .ok_or_else(|| not_yet("a permute with unrepresentable strides"))?,
        };
        let view = source_view.permute(map).ok_or_else(|| {
            if place.projections.is_empty() {
                internal("a permute with mismatched rank")
            } else {
                not_yet("a permute of an unsupported projected source")
            }
        })?;
        if source_element != result_element
            || source_view.dims() != source_dims
            || view.dims() != result_dims
        {
            return Err(if place.projections.is_empty() {
                internal("a permute with mismatched shape or element type")
            } else {
                not_yet("a permute of an unsupported projected source")
            });
        }
        // Address arithmetic in lane bodies uses signed 64-bit indices.
        let count = result_dims
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .ok_or_else(|| not_yet("a permute with unrepresentable element count"))?;
        if count == 0
            || count > i64::MAX as u64
            || view
                .linear_element_offset(count - 1)
                .is_none_or(|n| n > i64::MAX as u64)
        {
            return Err(not_yet("an empty or unrepresentable permute view"));
        }
        self.views.insert(slot, buffer);
        self.strided_views.insert(slot, view);
        Ok(())
    }

    /// Bind `destination ← source.reshape(shape)` as a zero-copy view.
    ///
    /// A reshape preserves the flat element order, so the view reads and
    /// writes the source buffer at the same flat index and needs no storage
    /// of its own. Only a source the body already names resolves — a kernel
    /// buffer or an earlier view — and only when the element type is unchanged
    /// and the element count is provably the same. An explicit shape must be
    /// a single-use literal matching the result axes; runtime shapes are refused.
    pub(super) fn tensor_reshape_view(
        &mut self,
        destination: &MirPlace,
        args: &[MirOperand],
        return_ty: MirType,
    ) -> Result<(), LowerError> {
        if !destination.projections.is_empty() {
            return Err(not_yet("a reshape stored through a projection"));
        }
        let [source, shape] = args else {
            return Err(not_yet("a reshape without exactly one shape operand"));
        };
        let slot = self.view_destination(destination)?;
        if !self.view_binding_available(destination, slot) {
            return Err(not_yet("a reshape assigned over an existing tensor"));
        }
        let MirOperand::Place(source_place) = source else {
            return Err(not_yet("a reshape of a tensor that is not a named place"));
        };
        if !source_place.projections.is_empty() {
            return Err(not_yet("a reshape of a projected tensor"));
        }
        let source_slot = match source_place.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        if self.strided_views.contains_key(&source_slot) {
            return Err(not_yet("a reshape of a strided view"));
        }
        let Some((buffer, _)) = self.buffer_for_place(source_place) else {
            return Err(not_yet("a reshape of a tensor that is not a kernel buffer"));
        };
        // These buffers read through a cell decoder the view cannot retarget
        // without moving storage; they stay refused by name.
        if buffer.record.is_some() {
            return Err(not_yet("a reshape of a record tensor in a lane body"));
        }
        if buffer.lanes.is_some() {
            return Err(not_yet("a reshape of a vector tensor in a lane body"));
        }
        let source_ty = radix_mir::local_ty::operand_ty(self.function(), source)
            .ok_or_else(|| internal("a reshape source with no type"))?;
        let Some((source_element, source_shape)) = tensor_type_parts(self.types(), source_ty)
        else {
            return Err(not_yet("a reshape of a tensor that is not a tensor"));
        };
        let Some((result_element, result_shape)) = tensor_type_parts(self.types(), return_ty)
        else {
            return Err(internal("a reshape with a non-tensor result"));
        };
        if source_element != result_element {
            return Err(not_yet("a reshape that changes the element type"));
        }
        let dims = radix_mir::figura::i64s_from_literal_index(result_shape, self.types());
        if self.reshape_literal_shape(shape).as_deref() != dims.as_deref() || dims.is_none() {
            return Err(not_yet(
                "a reshape whose shape operand does not prove the result shape",
            ));
        }
        let counts = |shape| {
            radix_mir::figura::i64s_from_literal_index(shape, self.types()).and_then(|dims| {
                dims.into_iter().try_fold(1u64, |count, dim| {
                    count.checked_mul(u64::try_from(dim).ok()?)
                })
            })
        };
        let equal = match (counts(source_shape), counts(result_shape)) {
            (Some(source), Some(result)) => source == result,
            _ => radix_mir::resident_view::symbolic_shape_counts_equal(
                source_shape,
                result_shape,
                self.types(),
            ),
        };
        if !equal {
            return Err(not_yet(
                "a reshape whose element count or shape the body cannot prove",
            ));
        }
        self.views.insert(slot, buffer);
        Ok(())
    }

    /// A bare literal temp, defined in the call's block and used only by this
    /// reshape, cannot have been mutated or escaped through an alias.
    fn reshape_literal_shape(&self, operand: &MirOperand) -> Option<Vec<i64>> {
        use radix_mir::read_analysis::{operand_slot, statement_destination_place};
        use radix_mir::visit::{MirVisitor, walk_function, walk_operand, walk_place};
        use radix_mir::{MirFunction, MirStatementKind};

        struct Uses {
            base: MirPlaceBase,
            count: usize,
        }
        impl MirVisitor for Uses {
            fn visit_operand(&mut self, operand: &MirOperand) {
                if matches!(operand, MirOperand::Temp(_))
                    && operand_slot(operand) == Some(self.base.clone())
                {
                    self.count += 1;
                }
                walk_operand(self, operand);
            }
            fn visit_place(&mut self, place: &MirPlace) {
                if place.base == self.base {
                    self.count += 1;
                }
                walk_place(self, place);
            }
        }
        let base = operand_slot(operand)?;
        if !matches!(base, MirPlaceBase::Temp(_))
            || matches!(operand, MirOperand::Place(place) if !place.projections.is_empty())
        {
            return None;
        }
        let function: &MirFunction = self.function();
        let mut uses = Uses {
            base: base.clone(),
            count: 0,
        };
        walk_function(&mut uses, function);
        // Exactly the definition and this reshape argument, including uses in
        // callees, conversions, projections, and terminators.
        if uses.count != 2 {
            return None;
        }
        let (block_index, call_index) = self.at;
        let block = function.blocks.get(block_index)?;
        let statement = block.statements[..call_index].iter().find(|statement| {
            statement_destination_place(statement)
                .is_some_and(|place| place.base == base && place.projections.is_empty())
        })?;
        let MirStatementKind::Construct { aggregate, .. } = &statement.kind else {
            return None;
        };
        if aggregate.kind != MirAggregateKind::Array {
            return None;
        }
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return None;
        };
        items
            .iter()
            .map(|item| match item {
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(value))) => {
                    Some(*value)
                }
                _ => None,
            })
            .collect()
    }

    pub(super) fn is_private_tensor_place(&self, place: &MirPlace) -> bool {
        match place.base {
            MirPlaceBase::Local(local) => self.private.tensors.contains_key(&Slot::Local(local)),
            MirPlaceBase::Temp(temp) => {
                self.private.tensors.contains_key(&Slot::Temp(temp))
                    || self.consts.is_materializable_tensor_temp(temp)
            }
        }
    }

    pub(super) fn private_tensor_dims(&self, ty: MirType) -> Result<(Cell, Vec<u64>), LowerError> {
        let (elem, dims) = match self.types().get(resolve(self.types(), ty)) {
            Type::Tensor(elem, shape) => {
                let dims = match self.types().get_index(*shape) {
                    IndexExpr::Literal(n) => vec![*n],
                    IndexExpr::Tuple(dims) => {
                        let mut out = Vec::with_capacity(dims.len());
                        for dim in dims {
                            let IndexExpr::Literal(d) = self.types().get_index(*dim) else {
                                return Err(not_yet(
                                    "a lane-local tensor with a non-constant shape (use a literal or specialized size parameter)",
                                ));
                            };
                            out.push(*d);
                        }
                        out
                    }
                    _ => {
                        return Err(not_yet(
                            "a lane-local tensor with a non-constant shape (use a literal or specialized size parameter)",
                        ));
                    }
                };
                (*elem, dims)
            }
            Type::BoundedArray { element, capacity } => {
                let IndexExpr::Literal(n) = self.types().get_index(*capacity) else {
                    return Err(not_yet(
                        "a lane-local tensor with a non-constant shape (use a literal or specialized size parameter)",
                    ));
                };
                (*element, vec![*n])
            }
            _ => {
                return Err(internal("a tensor aggregate whose type is not a tensor"));
            }
        };
        let len = checked_product(&dims)?;
        if i64::try_from(len).is_err() {
            return Err(impossible(
                "a lane-local tensor whose element count exceeds i64::MAX",
            ));
        }
        if super::super::types::non_native_width(self.types(), MirType::semantic(elem)).is_some() {
            // A lane-local bit-packed tensor has the same packed-storage
            // semantics as a parameter's, and this lowering does not pack a
            // private array: refuse by name rather than widening the cells.
            return Err(not_yet(
                "a lane-local bit-packed tensor<uK|iK> (packing is a device-buffer fact)",
            ));
        }
        if super::record_tensor(self.kernel().context, MirType::semantic(elem))?.is_some() {
            return Err(not_yet(
                "a lane-local record-element tensor (record packing is a device-buffer fact)",
            ));
        }
        let cell = cell(self.types(), MirType::semantic(elem))?;
        Ok((cell, dims))
    }

    fn private_tensor_spec(&self, ty: MirType) -> Result<(Cell, u64), LowerError> {
        let (cell, dims) = self.private_tensor_dims(ty)?;
        let len = checked_product(&dims)?;
        Ok((cell, len))
    }

    fn ensure_private_tensor(
        &mut self,
        slot: Slot,
        ty: MirType,
    ) -> Result<PrivateTensor, LowerError> {
        let (cell, dims) = self.private_tensor_dims(ty)?;
        let len = checked_product(&dims)?;
        if let Some(existing) = self.private.tensors.get(&slot) {
            if existing.cell != cell || existing.len != len || existing.init_readonly {
                return Err(internal(
                    "a lane-local tensor slot reassigned with a different type or length",
                ));
            }
            return Ok(existing.clone());
        }
        let name = format!("p{}", self.private.next_id);
        self.private.next_id += 1;
        self.private.arrays.push(PrivateArray {
            name: name.clone(),
            elem: KirType::Scalar(cell.scalar),
            len: Size::lit(len),
            max_len: None,
            init: None,
        });
        let info = PrivateTensor {
            name,
            cell,
            len,
            dims,
            init_readonly: false,
        };
        self.private.tensors.insert(slot, info.clone());
        Ok(info)
    }

    fn fill_private_tensor(
        &mut self,
        tensor: &PrivateTensor,
        fill: Option<Val>,
    ) -> Result<(), LowerError> {
        let Ok(limit) = i64::try_from(tensor.len) else {
            return Ok(());
        };
        if limit == 0 {
            return Ok(());
        }
        let (value, policy) = match fill {
            Some(val) => (
                self.cell_store_value(&tensor.cell, val)?,
                tensor.cell.policy,
            ),
            None => (zero_expr(tensor.cell.carrier), StorePolicy::Plain),
        };
        let loop_var = self.fresh();
        self.push(Stmt::For {
            var: loop_var,
            from: int_const(0),
            to: int_const(limit),
            step: Size::lit(1),
            law: None,
            body: vec![Stmt::Store {
                target: Place::Private {
                    array: tensor.name.clone(),
                    index: Box::new(Expr::Var(loop_var)),
                },
                value,
                width: AccessWidth::W1,
                policy,
                align: radix_kir::AlignFact::Element,
            }],
        });
        Ok(())
    }

    fn copy_private_tensor(&mut self, dest: &PrivateTensor, src: &PrivateTensor) {
        let Ok(limit) = i64::try_from(dest.len) else {
            return;
        };
        if limit == 0 {
            return;
        }
        let loop_var = self.fresh();
        let loaded = exact(
            Expr::Load {
                from: Place::Private {
                    array: src.name.clone(),
                    index: Box::new(Expr::Var(loop_var)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
            src.cell.carrier,
            src.cell.scalar,
        );
        self.push(Stmt::For {
            var: loop_var,
            from: int_const(0),
            to: int_const(limit),
            step: Size::lit(1),
            law: None,
            body: vec![Stmt::Store {
                target: Place::Private {
                    array: dest.name.clone(),
                    index: Box::new(Expr::Var(loop_var)),
                },
                value: loaded,
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
        });
    }

    pub(super) fn construct_tensor(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Result<(), LowerError> {
        let (MirAggregateKind::Tensor, MirAggregateFields::Ordered(items)) =
            (&aggregate.kind, &aggregate.fields)
        else {
            return Err(not_yet("a non-vacua lane-local tensor construction"));
        };
        if !items.is_empty() {
            return Err(not_yet("a non-vacua lane-local tensor construction"));
        }
        if !destination.projections.is_empty() {
            return Err(not_yet("a tensor constructed into a projected place"));
        }
        self.view_destination(destination)?;
        self.private_tensor_spec(aggregate.ty)?;
        if let MirPlaceBase::Temp(temp) = destination.base {
            self.consts.temp_aggregates.insert(
                temp,
                TempAggregate::EmptyTensor {
                    ty: aggregate.ty,
                    fill: None,
                },
            );
            return Ok(());
        }
        let (slot, _) = self.slot_of(destination)?;
        let tensor = self.ensure_private_tensor(slot, aggregate.ty)?;
        self.fill_private_tensor(&tensor, None)
    }

    pub(super) fn tensor_fill(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let [tensor_arg, fill_arg] = args else {
            return Err(internal("TensorFill with wrong arity"));
        };
        let destination =
            destination.ok_or_else(|| internal("TensorFill without a destination"))?;
        if !destination.projections.is_empty() {
            return Err(not_yet("TensorFill into a projected place"));
        }
        self.view_destination(destination)?;
        let src_place = match tensor_arg {
            MirOperand::Place(place) => {
                if !place.projections.is_empty() {
                    return Err(not_yet("TensorFill on a projected tensor"));
                }
                place.clone()
            }
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            MirOperand::Constant(_) | MirOperand::Value(_) => {
                return Err(not_yet("TensorFill on a non-place tensor"));
            }
        };
        if let MirPlaceBase::Temp(src_temp) = src_place.base
            && let Some((ty, _)) = self.consts.take_vacua_tensor(src_temp)
        {
            let (cell, _) = self.private_tensor_spec(ty)?;
            let fill_val = self.operand(fill_arg, Some(cell.carrier))?;
            let fill_val = self.bind(fill_val);
            if let MirPlaceBase::Temp(dst_temp) = destination.base {
                self.consts.temp_aggregates.insert(
                    dst_temp,
                    TempAggregate::EmptyTensor {
                        ty,
                        fill: Some(fill_val),
                    },
                );
                return Ok(());
            }
            let (slot, _) = self.slot_of(destination)?;
            let tensor = self.ensure_private_tensor(slot, ty)?;
            return self.fill_private_tensor(&tensor, Some(fill_val));
        }
        let src = match src_place.base {
            MirPlaceBase::Local(local) => self.private.tensors.get(&Slot::Local(local)).cloned(),
            MirPlaceBase::Temp(temp) => self.private.tensors.get(&Slot::Temp(temp)).cloned(),
        };
        let Some(src) = src else {
            return Err(not_yet("TensorFill on a non-local tensor"));
        };
        let fill_val = self.operand(fill_arg, Some(src.cell.carrier))?;
        let fill_val = self.bind(fill_val);
        let (slot, ty) = self.slot_of(destination)?;
        let dest = self.ensure_private_tensor(slot, ty)?;
        self.fill_private_tensor(&dest, Some(fill_val))
    }

    pub(super) fn assign_tensor(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
    ) -> Result<(), LowerError> {
        if !place.projections.is_empty() {
            return Err(not_yet("a lane-local tensor store through a projection"));
        }
        let source = match &value.kind {
            MirValueKind::Operand(MirOperand::Place(place)) => {
                if !place.projections.is_empty() {
                    return Err(not_yet(
                        "assigning a projected tensor into a lane-local tensor",
                    ));
                }
                place.clone()
            }
            MirValueKind::Operand(MirOperand::Temp(temp)) => MirPlace::temp(*temp),
            _ => {
                return Err(not_yet(
                    "assigning a computed tensor value to a lane-local tensor",
                ));
            }
        };
        let dest_slot = self.view_destination(place)?;
        if let MirPlaceBase::Temp(temp) = source.base
            && let Some((ty, fill)) = self.consts.take_vacua_tensor(temp)
        {
            let (slot, _) = self.slot_of(place)?;
            let tensor = self.ensure_private_tensor(slot, ty)?;
            return self.fill_private_tensor(&tensor, fill);
        }
        if let MirPlaceBase::Temp(temp) = source.base
            && let Some((ty, values)) = self.consts.take_const_tensor(temp)
        {
            let (slot, dest_ty) = self.slot_of(place)?;
            let target_ty = if self.is_tensor(dest_ty) { dest_ty } else { ty };
            let (cell, dims) = self.private_tensor_dims(target_ty)?;
            return self
                .materialize_const_private(slot, target_ty, cell, dims, values, None)
                .map(|_| ());
        }
        let src = match source.base {
            MirPlaceBase::Local(local) => self.private.tensors.get(&Slot::Local(local)).cloned(),
            MirPlaceBase::Temp(temp) => self.private.tensors.get(&Slot::Temp(temp)).cloned(),
        };
        // A reshape view forwards the source buffer to the destination name:
        // both address the same storage in the same flat element order.
        let source_slot = match source.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        if let Some(buffer) = self.views.get(&source_slot).cloned() {
            if !self.view_binding_available(place, dest_slot) {
                return Err(not_yet("a reshape assigned over an existing tensor"));
            }
            self.views.insert(dest_slot, buffer);
            if let Some(view) = self.strided_views.get(&source_slot).cloned() {
                self.strided_views.insert(dest_slot, view);
            }
            return Ok(());
        }
        let Some(src) = src else {
            return Err(not_yet(
                "copying a non-local tensor into a lane-local tensor",
            ));
        };
        let (slot, _) = self.slot_of(place)?;
        if src.init_readonly && !self.slot_is_mutable(slot) {
            self.private.tensors.insert(slot, src);
            let src_slot = match source.base {
                MirPlaceBase::Local(local) => Slot::Local(local),
                MirPlaceBase::Temp(temp) => Slot::Temp(temp),
            };
            if let Some(const_vals) = self.consts.private_values.get(&src_slot).cloned() {
                self.consts.private_values.insert(slot, const_vals);
            }
            return Ok(());
        }
        let dest = self.ensure_private_tensor(slot, value.ty)?;
        self.copy_private_tensor(&dest, &src);
        Ok(())
    }

    pub(super) fn private_tensor_of(
        &mut self,
        place: &MirPlace,
    ) -> Result<Option<PrivateTensor>, LowerError> {
        if place.projections.is_empty() {
            return Ok(None);
        }
        match place.base {
            MirPlaceBase::Local(local) => {
                Ok(self.private.tensors.get(&Slot::Local(local)).cloned())
            }
            MirPlaceBase::Temp(temp) => {
                if let Some(found) = self.private.tensors.get(&Slot::Temp(temp)) {
                    return Ok(Some(found.clone()));
                }
                if let Some((ty, fill)) = self.consts.take_vacua_tensor(temp) {
                    let tensor = self.ensure_private_tensor(Slot::Temp(temp), ty)?;
                    self.fill_private_tensor(&tensor, fill)?;
                    return Ok(Some(tensor));
                }
                if let Some((ty, values)) = self.consts.take_const_tensor(temp) {
                    let (cell, dims) = self.private_tensor_dims(ty)?;
                    let tensor = self.materialize_const_private(
                        Slot::Temp(temp),
                        ty,
                        cell,
                        dims,
                        values,
                        None,
                    )?;
                    return Ok(Some(tensor));
                }
                if let Some((ty, cell, values)) = self.consts.take_const_array(temp) {
                    let len = u64::try_from(values.len()).map_err(|_| {
                        impossible("a constant array whose element count overflows u64")
                    })?;
                    let tensor = self.materialize_const_private(
                        Slot::Temp(temp),
                        ty,
                        cell,
                        vec![len],
                        values,
                        None,
                    )?;
                    return Ok(Some(tensor));
                }
                Ok(None)
            }
        }
    }

    pub(super) fn private_linear_index(
        &mut self,
        private: &PrivateTensor,
        projections: &[MirProjection],
        is_store: bool,
    ) -> Result<Val, LowerError> {
        if let [projection] = projections
            && !private.dims.is_empty()
        {
            // WHY: `radix-mir-lower` flattens multi-axis tensor views (`MAT[[r, col]]`)
            // into one row-major `Index` / `ProvenIndex` projection, so accept a single
            // pre-linearized projection for multi-dimensional private tensors too and
            // bounds-check it against `private.len`.
            return self.private_index_for_dim(private.len, projection);
        }
        if projections.len() != private.dims.len() {
            return Err(not_yet(if is_store {
                "a lane-local tensor store whose projection count does not match its rank"
            } else {
                "a lane-local tensor read whose projection count does not match its rank"
            }));
        }
        let mut stride = private.len;
        let mut linear = Val {
            expr: int_const(0),
            carrier: Carrier::Int,
        };
        for (index_pos, (projection, &dim)) in projections.iter().zip(&private.dims).enumerate() {
            if dim == 0 {
                return Err(not_yet("a zero-sized constant tensor index"));
            }
            stride /= dim;
            let idx = self.private_index_for_dim(dim, projection)?;
            let term = if stride == 1 {
                idx
            } else {
                let s = i64::try_from(stride).map_err(|_| {
                    impossible("a lane-local tensor stride whose count exceeds i64::MAX")
                })?;
                Val {
                    expr: expr::mul(idx.expr, int_const(s)),
                    carrier: Carrier::Int,
                }
            };
            linear = if index_pos == 0 {
                term
            } else {
                Val {
                    expr: expr::add(linear.expr, term.expr),
                    carrier: Carrier::Int,
                }
            };
        }
        Ok(linear)
    }

    fn private_index_for_dim(
        &mut self,
        dim: u64,
        projection: &MirProjection,
    ) -> Result<Val, LowerError> {
        let operand = projection
            .index_operand()
            .ok_or_else(|| internal("a tensor projection that is not an index"))?;
        let index = self.operand(operand, Some(Carrier::Int))?;
        if !index.carrier.is_int() {
            return Err(internal("a tensor index that is not an integer"));
        }
        let checked =
            if projection.is_proven_index() || !self.bindings().policy.bounds.emits_checks() {
                index
            } else {
                let limit = i64::try_from(dim).map_err(|_| {
                    impossible("a lane-local tensor whose element count exceeds i64::MAX")
                })?;
                self.check_index_bounds(index, int_const(limit))
            };
        self.capture_proven_index_temp(projection, &checked);
        if projection.is_proven_index() {
            self.mark_proven(checked)
        } else {
            Ok(checked)
        }
    }

    pub(super) fn slot_can_track_const(&self, slot: Slot) -> bool {
        !self.slot_is_mutable(slot)
    }

    fn slot_is_mutable(&self, slot: Slot) -> bool {
        match slot {
            Slot::Temp(_) => false,
            Slot::Local(local) => self
                .function()
                .locals
                .iter()
                .any(|entry| entry.id == local && entry.mutable),
        }
    }

    pub(super) fn record_const_assign(&mut self, slot: Slot, value: &MirValue) {
        if self.slot_can_track_const(slot)
            && let Some(constant) = self.eval_const_mir_value(value)
        {
            self.consts.scalars.insert(slot, constant);
        } else {
            self.consts.scalars.remove(&slot);
        }
    }

    pub(super) fn record_const_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        operand: &MirOperand,
    ) {
        if !destination.projections.is_empty() {
            return;
        }
        let Ok((slot, _)) = self.slot_of(destination) else {
            return;
        };
        if !self.slot_can_track_const(slot) {
            self.consts.scalars.remove(&slot);
            return;
        }
        if let Some(raw) = self.eval_const_mir_operand(operand, Some(conversion.source_ty))
            && let Ok(target_cell) = cell(self.types(), conversion.target_ty)
            && let Some(fitted) = fit_constant_to_scalar(raw, target_cell.scalar)
        {
            self.consts.scalars.insert(slot, fitted);
        } else {
            self.consts.scalars.remove(&slot);
        }
    }

    fn eval_const_mir_operand(
        &self,
        operand: &MirOperand,
        hint_ty: Option<MirType>,
    ) -> Option<Constant> {
        let constant = match operand {
            MirOperand::Constant(MirConstant::Int(v)) => Constant::Int {
                ty: ScalarType::I64,
                value: i128::from(*v),
            },
            MirOperand::Constant(MirConstant::UInt(v)) => Constant::Int {
                ty: ScalarType::U64,
                value: i128::from(*v),
            },
            MirOperand::Constant(MirConstant::Float(v)) => Constant::Float {
                ty: ScalarType::F64,
                value: *v,
            },
            MirOperand::Constant(MirConstant::Bool(v)) => Constant::Bool(*v),
            MirOperand::Constant(_) | MirOperand::Value(_) => return None,
            MirOperand::Temp(temp) => self.consts.scalars.get(&Slot::Temp(*temp)).copied()?,
            MirOperand::Place(place) if place.projections.is_empty() => {
                let (slot, _) = self.slot_of(place).ok()?;
                self.consts.scalars.get(&slot).copied()?
            }
            MirOperand::Place(_) => return None,
        };
        if let Some(ty) = hint_ty
            && super::super::types::non_native_width(self.types(), ty).is_none()
            && let Ok(c) = cell(self.types(), ty)
        {
            fit_constant_to_scalar(constant, c.scalar).or(Some(constant))
        } else {
            Some(constant)
        }
    }

    fn eval_const_mir_value(&self, value: &MirValue) -> Option<Constant> {
        let evaluated = match &value.kind {
            MirValueKind::Operand(operand) => self.eval_const_mir_operand(operand, Some(value.ty)),
            MirValueKind::Unary {
                op: MirUnOp::Neg,
                operand,
            } => match self.eval_const_mir_operand(operand, Some(value.ty))? {
                Constant::Int { ty, value: v } => {
                    v.checked_neg().map(|neg| Constant::Int { ty, value: neg })
                }
                Constant::Float { ty, value: v } => Some(Constant::Float { ty, value: -v }),
                Constant::Bool(_) => None,
            },
            MirValueKind::Unary {
                op: MirUnOp::Not,
                operand,
            } => match self.eval_const_mir_operand(operand, Some(value.ty))? {
                Constant::Bool(b) => Some(Constant::Bool(!b)),
                Constant::Int { .. } | Constant::Float { .. } => None,
            },
            _ => None,
        }?;
        if super::super::types::non_native_width(self.types(), value.ty).is_none()
            && let Ok(target_cell) = cell(self.types(), value.ty)
        {
            fit_constant_to_scalar(evaluated, target_cell.scalar)
        } else {
            Some(evaluated)
        }
    }

    pub(super) fn try_extract_const_array(
        &self,
        aggregate: &MirAggregate,
    ) -> Option<(Cell, Vec<Constant>)> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return None;
        };
        let elem = match self.types().get(resolve(self.types(), aggregate.ty)) {
            Type::Array(elem) | Type::BoundedArray { element: elem, .. } => *elem,
            _ => return None,
        };
        let elem_ty = MirType::semantic(elem);
        if super::super::types::non_native_width(self.types(), elem_ty).is_some() {
            return None;
        }
        let elem_cell = cell(self.types(), elem_ty).ok()?;
        let mut values = Vec::with_capacity(items.len());
        for item in items {
            let MirAggregateItem::Operand(operand) = item else {
                return None;
            };
            let raw = self.eval_const_mir_operand(operand, Some(elem_ty))?;
            values.push(fit_constant_to_scalar(raw, elem_cell.scalar)?);
        }
        Some((elem_cell, values))
    }

    /// Retain the ordered element operands of a bounded-array aggregate whose
    /// elements are runtime values. Only a literal-capacity bounded list has
    /// the lane stack storage the assign spills into; everything else (an
    /// unbounded list, a shape list, a computed capacity, a packed or
    /// record element) keeps the dead-array refusal.
    pub(super) fn try_retain_operand_array(
        &self,
        aggregate: &MirAggregate,
    ) -> Option<(Cell, Vec<MirOperand>)> {
        if !matches!(
            self.types().get(resolve(self.types(), aggregate.ty)),
            Type::BoundedArray { .. }
        ) {
            return None;
        }
        let (cell, dims) = self.private_tensor_dims(aggregate.ty).ok()?;
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return None;
        };
        let operands = items
            .iter()
            .map(|item| match item {
                MirAggregateItem::Operand(operand) => Some(operand.clone()),
                MirAggregateItem::Spread(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let len = checked_product(&dims).ok()?;
        if operands.len() as u64 != len {
            return None;
        }
        Some((cell, operands))
    }

    pub(super) fn place_is_array(&self, place: &MirPlace) -> bool {
        if !place.projections.is_empty() {
            return false;
        }
        let Ok((_, ty)) = self.slot_of(place) else {
            return false;
        };
        matches!(
            self.types().get(resolve(self.types(), ty)),
            Type::BoundedArray { .. } | Type::Array(_)
        )
    }

    pub(super) fn is_const_array_assign(&self, value: &MirValue) -> bool {
        match &value.kind {
            MirValueKind::Operand(MirOperand::Temp(temp)) => {
                self.consts.is_const_array_temp(*temp)
                    || self.consts.private_values.contains_key(&Slot::Temp(*temp))
            }
            MirValueKind::Operand(MirOperand::Place(place)) if place.projections.is_empty() => {
                match place.base {
                    MirPlaceBase::Temp(temp) => {
                        self.consts.is_const_array_temp(temp)
                            || self.consts.private_values.contains_key(&Slot::Temp(temp))
                    }
                    MirPlaceBase::Local(local) => {
                        self.consts.private_values.contains_key(&Slot::Local(local))
                    }
                }
            }
            _ => false,
        }
    }

    /// Whether `value` copies a bounded-array aggregate temp that kept its
    /// runtime element operands for this assign to spill.
    pub(super) fn is_operand_array_assign(&self, value: &MirValue) -> bool {
        match &value.kind {
            MirValueKind::Operand(MirOperand::Temp(temp)) => {
                self.consts.is_operand_array_temp(*temp)
            }
            MirValueKind::Operand(MirOperand::Place(place)) if place.projections.is_empty() => {
                matches!(place.base, MirPlaceBase::Temp(temp) if self.consts.is_operand_array_temp(temp))
            }
            _ => false,
        }
    }

    pub(super) fn assign_const_array(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
    ) -> Result<(), LowerError> {
        if !place.projections.is_empty() {
            return Err(not_yet("a store through a place projection"));
        }
        let source = match &value.kind {
            MirValueKind::Operand(MirOperand::Place(place)) if place.projections.is_empty() => {
                place.clone()
            }
            MirValueKind::Operand(MirOperand::Temp(temp)) => MirPlace::temp(*temp),
            _ => return Err(not_yet("an array aggregate construction")),
        };
        let (slot, dest_ty) = self.slot_of(place)?;
        let (cell, dims) = self.private_tensor_dims(dest_ty)?;
        let (src_values, existing_ro) = match source.base {
            MirPlaceBase::Temp(temp) => {
                if let Some((_, _, values)) = self.consts.take_const_array(temp) {
                    (values, None)
                } else if let Some((_, values)) = self.consts.private_values.get(&Slot::Temp(temp))
                {
                    (
                        values.clone(),
                        self.private.tensors.get(&Slot::Temp(temp)).cloned(),
                    )
                } else if let Some((_, source_cell, items)) = self.consts.take_operands_array(temp)
                {
                    if source_cell != cell || items.len() as u64 != checked_product(&dims)? {
                        return Err(not_yet(
                            "an array aggregate with a different destination shape",
                        ));
                    }
                    return self.spill_operand_array(slot, dest_ty, &items);
                } else {
                    return Err(not_yet("an array aggregate construction"));
                }
            }
            MirPlaceBase::Local(local) => {
                if let Some((_, values)) = self.consts.private_values.get(&Slot::Local(local)) {
                    (
                        values.clone(),
                        self.private.tensors.get(&Slot::Local(local)).cloned(),
                    )
                } else {
                    return Err(not_yet("an array aggregate construction"));
                }
            }
        };
        let len = checked_product(&dims)?;
        if src_values.len() as u64 != len {
            return Err(not_yet(
                "a constant array whose element count differs from destination capacity",
            ));
        }
        self.materialize_const_private(slot, dest_ty, cell, dims, src_values, existing_ro)
            .map(|_| ())
    }

    /// Spill a bounded-array aggregate's retained runtime element operands
    /// into the destination slot's private array, one constant-index store
    /// per element (the mutable arm of `materialize_const_private`, with
    /// captured values instead of constants).
    fn spill_operand_array(
        &mut self,
        slot: Slot,
        dest_ty: MirType,
        items: &[Val],
    ) -> Result<(), LowerError> {
        let tensor = self.ensure_private_tensor(slot, dest_ty)?;
        for (index, value) in items.iter().enumerate() {
            let idx = i64::try_from(index)
                .map_err(|_| impossible("a constant array index exceeding i64::MAX"))?;
            let stored = self.cell_store_value(&tensor.cell, value.clone())?;
            self.push(Stmt::Store {
                target: Place::Private {
                    array: tensor.name.clone(),
                    index: Box::new(int_const(idx)),
                },
                value: stored,
                width: AccessWidth::W1,
                policy: tensor.cell.policy,
                align: radix_kir::AlignFact::Element,
            });
        }
        Ok(())
    }

    pub(super) fn tensor_from_flat(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        if !(3..=4).contains(&args.len()) {
            return Err(internal("TensorFromFlat with wrong arity"));
        }
        let destination =
            destination.ok_or_else(|| internal("TensorFromFlat without a destination"))?;
        if !destination.projections.is_empty() {
            return Err(not_yet("TensorFromFlat into a projected place"));
        }
        self.view_destination(destination)?;
        let seed_temp = match &args[0] {
            MirOperand::Temp(temp) => *temp,
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Temp(temp) => temp,
                MirPlaceBase::Local(_) => {
                    return Err(not_yet("TensorFromFlat on a non-constant tensor"));
                }
            },
            _ => return Err(not_yet("TensorFromFlat on a non-constant tensor")),
        };
        let Some((seed_ty, _)) = self.consts.take_vacua_tensor(seed_temp) else {
            return Err(not_yet("TensorFromFlat on a non-constant tensor"));
        };
        let (target_cell, dims) = self.private_tensor_dims(seed_ty)?;
        let target_len = checked_product(&dims)?;
        let flat_values = match &args[1] {
            MirOperand::Temp(temp) => self
                .consts
                .const_array_values(*temp)
                .map(<[Constant]>::to_vec)
                .or_else(|| {
                    self.consts
                        .private_values
                        .get(&Slot::Temp(*temp))
                        .map(|(_, vals)| vals.clone())
                }),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Temp(temp) => self
                    .consts
                    .const_array_values(temp)
                    .map(<[Constant]>::to_vec)
                    .or_else(|| {
                        self.consts
                            .private_values
                            .get(&Slot::Temp(temp))
                            .map(|(_, vals)| vals.clone())
                    }),
                MirPlaceBase::Local(local) => self
                    .consts
                    .private_values
                    .get(&Slot::Local(local))
                    .map(|(_, vals)| vals.clone()),
            },
            _ => None,
        }
        .ok_or_else(|| not_yet("TensorFromFlat from a non-constant flat array"))?;

        let mut values = Vec::with_capacity(flat_values.len());
        for c in flat_values {
            let fitted = fit_constant_to_scalar(c, target_cell.scalar).ok_or_else(|| {
                internal("TensorFromFlat constant element cannot fit target cell type")
            })?;
            values.push(fitted);
        }
        let target_len_usize = usize::try_from(target_len)
            .map_err(|_| impossible("a constant tensor whose element count exceeds usize::MAX"))?;
        if values.len() < target_len_usize {
            let Some(fill_arg) = args.get(3) else {
                return Err(not_yet(
                    "TensorFromFlat whose flat length is shorter than tensor capacity",
                ));
            };
            let fill_c = self
                .eval_const_mir_operand(fill_arg, None)
                .and_then(|c| fit_constant_to_scalar(c, target_cell.scalar))
                .ok_or_else(|| not_yet("TensorFromFlat with a non-constant fill value"))?;
            values.resize(target_len_usize, fill_c);
        } else if values.len() != target_len_usize {
            return Err(not_yet(
                "TensorFromFlat whose flat length exceeds tensor capacity",
            ));
        }

        if let MirPlaceBase::Temp(dst_temp) = destination.base {
            self.consts.temp_aggregates.insert(
                dst_temp,
                TempAggregate::ConstTensor {
                    ty: seed_ty,
                    values,
                },
            );
            return Ok(());
        }
        let (slot, dest_ty) = self.slot_of(destination)?;
        let target_ty = if self.is_tensor(dest_ty) {
            dest_ty
        } else {
            seed_ty
        };
        let (cell, dims) = self.private_tensor_dims(target_ty)?;
        self.materialize_const_private(slot, target_ty, cell, dims, values, None)
            .map(|_| ())
    }

    fn materialize_const_private(
        &mut self,
        slot: Slot,
        ty: MirType,
        cell: Cell,
        dims: Vec<u64>,
        values: Vec<Constant>,
        existing_ro: Option<PrivateTensor>,
    ) -> Result<PrivateTensor, LowerError> {
        let len = checked_product(&dims)?;
        if len == 0 {
            return Err(not_yet("zero-length constant lookup table"));
        }
        let mut fitted = Vec::with_capacity(values.len());
        for c in values {
            fitted.push(fit_constant_to_scalar(c, cell.scalar).ok_or_else(|| {
                internal("constant array element cannot fit destination cell type")
            })?);
        }
        let is_mutable = self.slot_is_mutable(slot);
        if !is_mutable
            && let Some(existing) = existing_ro
            && existing.init_readonly
            && existing.cell == cell
            && existing.dims == dims
        {
            self.private.tensors.insert(slot, existing.clone());
            self.consts.private_values.insert(slot, (ty, fitted));
            return Ok(existing);
        }
        if !is_mutable {
            let elem = KirType::Scalar(cell.scalar);
            if let Some(array) = self
                .private
                .inherited
                .iter()
                .chain(&self.private.arrays)
                .find(|array| {
                    array.elem == elem
                        && array.len == Size::lit(len)
                        && array.init.as_ref().is_some_and(|init| {
                            init.len() == fitted.len()
                                // Numeric equality would merge +0 with -0 and lose NaN payloads.
                                && init.iter().zip(&fitted).all(|(a, b)| match (a, b) {
                                    (
                                        Constant::Float { ty: at, value: av },
                                        Constant::Float { ty: bt, value: bv },
                                    ) => at == bt && av.to_bits() == bv.to_bits(),
                                    _ => a == b,
                                })
                        })
                })
            {
                let info = PrivateTensor {
                    name: array.name.clone(),
                    cell,
                    len,
                    dims,
                    init_readonly: true,
                };
                self.private.tensors.insert(slot, info.clone());
                self.consts.private_values.insert(slot, (ty, fitted));
                return Ok(info);
            }
        }
        let name = format!("p{}", self.private.next_id);
        self.private.next_id += 1;
        if !is_mutable {
            self.private.arrays.push(PrivateArray {
                name: name.clone(),
                elem: KirType::Scalar(cell.scalar),
                len: Size::lit(len),
                max_len: None,
                init: Some(fitted.clone()),
            });
            let info = PrivateTensor {
                name,
                cell,
                len,
                dims,
                init_readonly: true,
            };
            self.private.tensors.insert(slot, info.clone());
            self.consts.private_values.insert(slot, (ty, fitted));
            Ok(info)
        } else {
            self.private.arrays.push(PrivateArray {
                name: name.clone(),
                elem: KirType::Scalar(cell.scalar),
                len: Size::lit(len),
                max_len: None,
                init: None,
            });
            for (index, constant) in fitted.iter().enumerate() {
                let idx = i64::try_from(index)
                    .map_err(|_| impossible("a constant array index exceeding i64::MAX"))?;
                let carrier_const = match constant {
                    Constant::Bool(flag) => Constant::Bool(*flag),
                    Constant::Int { value, .. } => Constant::Int {
                        ty: cell.carrier.scalar(),
                        value: *value,
                    },
                    Constant::Float { value, .. } => Constant::Float {
                        ty: cell.carrier.scalar(),
                        value: *value,
                    },
                };
                let stored = self.cell_store_value(
                    &cell,
                    Val {
                        expr: Expr::Const(carrier_const),
                        carrier: cell.carrier,
                    },
                )?;
                self.push(Stmt::Store {
                    target: Place::Private {
                        array: name.clone(),
                        index: Box::new(int_const(idx)),
                    },
                    value: stored,
                    width: AccessWidth::W1,
                    policy: cell.policy,
                    align: radix_kir::AlignFact::Element,
                });
            }
            let info = PrivateTensor {
                name,
                cell,
                len,
                dims,
                init_readonly: false,
            };
            self.private.tensors.insert(slot, info.clone());
            Ok(info)
        }
    }
}

fn checked_product(dims: &[u64]) -> Result<u64, LowerError> {
    let mut total: u64 = 1;
    for dim in dims {
        total = total
            .checked_mul(*dim)
            .ok_or_else(|| impossible("a lane-local tensor whose element count overflows u64"))?;
    }
    Ok(total)
}

fn fit_constant_to_scalar(constant: Constant, target: ScalarType) -> Option<Constant> {
    match (constant, target) {
        (Constant::Bool(flag), ScalarType::Bool) => Some(Constant::Bool(flag)),
        (Constant::Int { value, .. }, target) => {
            if let Some((lo, hi)) = semantics::integer_range(target) {
                if (lo..=hi).contains(&value) {
                    Some(Constant::Int { ty: target, value })
                } else {
                    None
                }
            } else if let Some(width) = semantics::bits_width(target) {
                let mask = i128::from(semantics::bits_mask(width));
                if (0..=mask).contains(&value) {
                    Some(Constant::Int { ty: target, value })
                } else {
                    None
                }
            } else if target.is_float() {
                #[allow(clippy::cast_precision_loss)]
                fit_float_constant(value as f64, target)
            } else {
                None
            }
        }
        (Constant::Float { value, .. }, target) if target.is_float() => {
            fit_float_constant(value, target)
        }
        _ => None,
    }
}

/// Round `value` to the float `target` exactly, as the KIR constant's `f64`
/// carrier. `f16` and `bf16` are storage only, so their constant keeps the
/// value tag `f32` and carries the value rounded to the cell's format.
fn fit_float_constant(value: f64, target: ScalarType) -> Option<Constant> {
    let narrowed = semantics::f64_to_f32(value, Rounding::NearestEven);
    let (ty, value) = match target {
        ScalarType::F32 => (ScalarType::F32, f64::from(narrowed)),
        ScalarType::F64 => (ScalarType::F64, value),
        ScalarType::F16 => (
            ScalarType::F32,
            f64::from(semantics::half_to_f32(semantics::f32_to_f16(
                narrowed,
                Rounding::NearestEven,
            ))),
        ),
        ScalarType::Bf16 => (
            ScalarType::F32,
            f64::from(semantics::bf16_to_f32(semantics::f32_to_bf16(
                narrowed,
                Rounding::NearestEven,
            ))),
        ),
        _ => return None,
    };
    Some(Constant::Float { ty, value })
}

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tests;
