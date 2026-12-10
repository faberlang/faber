//! Tensor and sparse storage operations: shape, reshape, element get and set, fill,
//! create, flat construction, flatten, materialize, expand, copy, shift, and clamp.

use super::{
    BuiltinEdgePolicy, CustomEdgePolicyId, ERR_ACCIPE_INVALID_INDEX, ERR_CREA_INVALID_SHAPE,
    ERR_ELEMENT_COUNT_OVERFLOW, ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_RESHAPE_COUNT,
    ERR_PONDE_INVALID_INDEX, MatrixValue, MirBuiltinEdgePolicy, MirEdgePolicy, MirOperand, MirType,
    NumericWidth, Rc, RefCell, Runner, RunnerCustomEdgePolicy, RunnerError, Span,
    TensorEdgeResolution, TensorValue, Type, Value, array_value, matrix_coordinates,
    tensor_element_count, tensor_flat_offset, tensor_shape_element_count, tensor_value_like,
    tensor_value_typed,
};
use radix_mir_values::tensor_concat::{concat_axis, slice_axis};
use radix_runtime_contract::trap::Trap;
use std::cell::Ref;

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Return a fresh dimension list from a tensor, or `[rows, columns]` from a register matrix.
    pub(super) fn tensor_shape(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor shape arity"));
        };
        match self.eval_operand(receiver, span)? {
            Value::Tensor(cell) => {
                let shape = cell
                    .borrow()
                    .shape
                    .iter()
                    .copied()
                    .map(Value::Int)
                    .collect();
                Ok(array_value(shape))
            }
            Value::Matrix(matrix) => {
                let borrow = matrix.borrow();
                let shape = vec![
                    Value::Int(i64::from(borrow.rows)),
                    Value::Int(i64::from(borrow.columns)),
                ];
                Ok(array_value(shape))
            }
            other => Err(RunnerError::internal(
                span,
                format!("tensor receiver type mismatch: {other:?}"),
            )),
        }
    }

    /// Create a storage-sharing reshape; element count must match and the layout must admit the
    /// view.
    pub(super) fn tensor_reshape(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, shape] = args else {
            return Err(RunnerError::internal(span, "tensor reshape arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = self.shape_arg(shape, span, ERR_FORMA_RESHAPE_COUNT)?;
        let borrow = tensor.borrow();
        let count = borrow
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor reshape input layout is invalid"))?;
        Self::ensure_tensor_element_count(&shape, count, span, ERR_FORMA_ELEMENT_COUNT)?;
        let view = borrow.reshaped_view(shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor reshape requires a layout-preserving view")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Read tensor or matrix coordinates. Non-option results reject misses; option results return
    /// `Nil`. Invalid coordinate carriers still fail, and device-read or custom-edge errors are not
    /// misses.
    pub(super) fn tensor_get(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, index] = args else {
            return Err(RunnerError::internal(span, "tensor get arity"));
        };
        let tensor = match self.eval_operand(receiver, span)? {
            Value::Tensor(cell) => cell,
            // Matrices share coordinate rules but have a separate register-value backing.
            Value::Matrix(matrix) => {
                return self.matrix_tensor_get(&matrix, index, return_ty, span);
            }
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor receiver type mismatch: {other:?}"),
                ));
            }
        };
        // Retain validated index cells to avoid an extent-vector allocation.
        let index = self.index_cells_arg(index, span, ERR_ACCIPE_INVALID_INDEX)?;
        let checked = !matches!(self.types.get(return_ty.semantic_id()), Type::Option(_));
        self.tensor_get_at_cells(&tensor, &index.borrow(), checked, span)
    }

    /// Read two matrix coordinates; optional misses yield `Nil`, strict misses fail.
    pub(super) fn matrix_tensor_get(
        &mut self,
        matrix: &Rc<RefCell<MatrixValue>>,
        index: &MirOperand,
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let index = self.index_cells_arg(index, span, ERR_ACCIPE_INVALID_INDEX)?;
        let checked = !matches!(self.types.get(return_ty.semantic_id()), Type::Option(_));
        let cell = matrix_coordinates(&index.borrow()).and_then(|(row, column)| {
            let borrow = matrix.borrow();
            if row < borrow.rows && column < borrow.columns {
                borrow.cell(row, column).cloned()
            } else {
                None
            }
        });
        match cell {
            Some(value) => Ok(value),
            None if checked => Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX)),
            None => Ok(Value::Nil),
        }
    }

    /// Apply a checked coordinate store through tensor or matrix shared storage, returning `Unit`.
    pub(super) fn tensor_set(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, index, value] = args else {
            return Err(RunnerError::internal(span, "tensor set arity"));
        };
        self.write_tensor_element(receiver, index, value, span)
    }

    /// Read the dense backing used for sparse tensors; invalid coordinates or absent cells are
    /// errors.
    pub(super) fn sparse_get(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, index] = args else {
            return Err(RunnerError::internal(span, "sparse get arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let index = self.shape_arg(index, span, ERR_ACCIPE_INVALID_INDEX)?;
        let shape = tensor.borrow().shape.clone();
        let Some(offset) = tensor_flat_offset(&shape, &index) else {
            return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
        };
        self.tensor_read_at(&tensor, offset, span)?
            .ok_or_else(|| RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX))
    }

    /// Get a direct modular/saturating word width; other types yield `None`.
    pub(super) fn word_family_width_of(&self, ty: MirType) -> Option<NumericWidth> {
        match self.types.get(ty.semantic_id()) {
            Type::ModularWord(width) | Type::SaturatingWord(width) => Some(*width),
            _ => None,
        }
    }

    /// Write the dense sparse carrier through the tensor store path.
    pub(super) fn sparse_set(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, index, value] = args else {
            return Err(RunnerError::internal(span, "sparse set arity"));
        };
        self.write_tensor_element(receiver, index, value, span)
    }

    /// Store through shared tensor/matrix coordinates and view strides; reject edge views or
    /// invalid indices.
    pub(super) fn write_tensor_element(
        &mut self,
        receiver: &MirOperand,
        index: &MirOperand,
        value: &MirOperand,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let tensor = match self.eval_operand(receiver, span)? {
            Value::Tensor(cell) => cell,
            // Matrix stores mutate the shared register backing, preserving alias visibility.
            Value::Matrix(matrix) => {
                return self.write_matrix_element(&matrix, index, value, span);
            }
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor receiver type mismatch: {other:?}"),
                ));
            }
        };
        let index = self.shape_arg(index, span, ERR_PONDE_INVALID_INDEX)?;
        let value = self.eval_operand(value, span)?;
        let borrow = tensor.borrow();
        let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
            return Err(RunnerError::trap(span, &Trap::TensorStoreOutOfBounds));
        };
        // Physical bounds alone are insufficient for strided/expanded views; use the logical
        // writer.
        borrow
            .set_value_at(offset, value)
            .ok_or_else(|| RunnerError::trap(span, &Trap::TensorStoreOutOfBounds))?;
        Ok(Value::Unit)
    }

    /// Mutate a shared matrix cell; invalid coordinates/backing fail.
    pub(super) fn write_matrix_element(
        &mut self,
        matrix: &Rc<RefCell<MatrixValue>>,
        index: &MirOperand,
        value: &MirOperand,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let index = self.index_cells_arg(index, span, ERR_PONDE_INVALID_INDEX)?;
        let value = self.eval_operand(value, span)?;
        let written = matrix_coordinates(&index.borrow()).is_some_and(|(row, column)| {
            let mut borrow = matrix.borrow_mut();
            row < borrow.rows
                && column < borrow.columns
                && borrow
                    .cell_mut(row, column)
                    .map(|cell| *cell = value)
                    .is_some()
        });
        if !written {
            return Err(RunnerError::trap(span, &Trap::TensorStoreOutOfBounds));
        }
        Ok(Value::Unit)
    }

    /// Return a fresh filled tensor; preserve shape/compatible backing kind.
    pub(super) fn tensor_fill(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, value] = args else {
            return Err(RunnerError::internal(span, "tensor fill arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let value = self.eval_operand(value, span)?;
        let values = self.tensor_fill_values(&tensor, value, span)?;
        let shape = tensor.borrow().shape.clone();
        tensor_value_like(values, &tensor, shape, span)
    }

    /// Fill existing storage for dropped-result statements, returning `Unit`. Aliases see writes
    /// through view strides; bound-result fills instead use `tensor_fill`.
    ///
    /// # Errors
    ///
    /// Propagates operand/broadcast/layout failures and refuses edge-view writes. No rollback.
    pub(crate) fn tensor_fill_in_place(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, value] = args else {
            return Err(RunnerError::internal(span, "tensor fill arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let value = self.eval_operand(value, span)?;
        let values = self.tensor_fill_values(&tensor, value, span)?;
        // The cloned layout still shares its allocation, so writes remain visible through aliases.
        let snapshot = tensor.borrow().clone();
        for (index, value) in values.into_iter().enumerate() {
            snapshot.set_value_at(index, value).ok_or_else(|| {
                RunnerError::internal(span, "tensor fill receiver is a lazy edge view")
            })?;
        }
        Ok(Value::Unit)
    }

    /// Repeat scalar fills. Tensor fill count must be nonzero and divide the target count. Prefix
    /// shapes repeat each cell; other shapes cycle the block, without requiring a matching suffix.
    pub(super) fn tensor_fill_values(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        value: Value,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let borrow = tensor.borrow();
        let shape = borrow.shape.clone();
        let count = borrow
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor fill input layout is invalid"))?;
        match value {
            Value::Tensor(fill_cell) => {
                let fill_shape = fill_cell.borrow().shape.clone();
                let fill_data = self.tensor_logical_values(&fill_cell, span)?;
                let fill_count = fill_data.len();
                if fill_count == 0 || count % fill_count != 0 {
                    return Err(RunnerError::internal(
                        span,
                        "tensor fill: fill tensor element count must divide receiver element count",
                    ));
                }
                let repeats = count / fill_count;
                if shape.starts_with(&fill_shape) {
                    // Prefix fills repeat cells across trailing dimensions.
                    Ok(fill_data
                        .iter()
                        .flat_map(|v| std::iter::repeat_n(v, repeats))
                        .map(|v| v.clone().copied_register_class())
                        .collect())
                } else {
                    // Other shapes tile the whole block, without a suffix-shape check.
                    Ok(fill_data
                        .iter()
                        .cycle()
                        .take(count)
                        .map(|v| v.clone().copied_register_class())
                        .collect())
                }
            }
            _ => Ok(value.repeated_stores(count)),
        }
    }

    /// Allocate from `[_receiver, fill, shape]` using the result element type; receiver is unread.
    pub(super) fn tensor_create(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [_receiver, fill, shape] = args else {
            return Err(RunnerError::internal(span, "tensor create arity"));
        };
        let shape = self.shape_arg(shape, span, ERR_CREA_INVALID_SHAPE)?;
        let fill = self.eval_operand(fill, span)?;
        let count = tensor_element_count(&shape, span)?;
        let element = self.tensor_element_type(return_ty);
        tensor_value_typed(
            self.types,
            fill.repeated_stores(count),
            element,
            shape,
            span,
        )
    }

    /// Construct from a list with exact count, or pad with an explicit fill operand. Literal result
    /// dimensions override the lowered shape operand; oversized padded input is an internal error.
    pub(super) fn tensor_from_flat(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Generic lowering may retain unresolved shape operands; prefer instantiated literal
        // dimensions.
        let static_shape = radix_mir::list_tensor_conversion::literal_tensor_dims(
            return_ty.semantic_id(),
            self.types,
        );
        let [_receiver, flat, shape, fill] = args else {
            // The padded form carries a real fill operand for cells beyond the list length.
            let [_receiver, flat, shape] = args else {
                return Err(RunnerError::internal(span, "tensor from flat arity"));
            };
            return self.tensor_from_flat_exact(flat, shape, static_shape, return_ty, span);
        };
        let flat = self.array_arg(flat, span)?;
        let shape = self.conversion_shape_arg(shape, span)?;
        let shape = static_shape.unwrap_or(shape);
        let count = tensor_shape_element_count(&shape)
            .ok_or_else(|| RunnerError::internal(span, ERR_ELEMENT_COUNT_OVERFLOW))?;
        // Never read unused capacity slots; pad only with the explicit caller value.
        if flat.len() > count {
            return Err(RunnerError::internal(
                span,
                radix_mir::list_tensor_conversion::LIST_TO_TENSOR_STRUCTA_COUNT_MSG,
            ));
        }
        let fill = self.eval_operand(fill, span)?;
        let mut data = flat;
        data.resize(count, fill);
        let element = self.tensor_element_type(return_ty);
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Require exact list length against static shape, or runtime shape if static dimensions are
    /// absent.
    pub(super) fn tensor_from_flat_exact(
        &mut self,
        flat: &MirOperand,
        shape: &MirOperand,
        static_shape: Option<Vec<i64>>,
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let flat = self.array_arg(flat, span)?;
        let shape = self.conversion_shape_arg(shape, span)?;
        let shape = static_shape.unwrap_or(shape);
        Self::ensure_tensor_element_count(
            &shape,
            flat.len(),
            span,
            radix_mir::list_tensor_conversion::LIST_TO_TENSOR_STRUCTA_COUNT_MSG,
        )?;
        let element = self.tensor_element_type(return_ty);
        tensor_value_typed(self.types, flat, element, shape, span)
    }

    /// Copy logical cells into a list, packing complex elements when supported; reject unresolved
    /// shifts.
    pub(super) fn tensor_flatten(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor flatten arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        if tensor.borrow().has_unresolved_edge_shift() {
            return Err(RunnerError::internal(
                span,
                "tensor flatten cannot escape unresolved shifted edges",
            ));
        }
        let complex_layout = tensor.borrow().data.complex_layout();
        let data = self.tensor_logical_values(&tensor, span)?;
        if self
            .packed_complex_list_format(return_ty.semantic_id(), span)?
            .is_some()
        {
            return self.list_value_for_type(return_ty.semantic_id(), data, span);
        }
        if let Some(layout) = complex_layout {
            let cell = radix_mir_values::dense::ComplexListCell::from_values(layout.format(), data)
                .ok_or_else(|| RunnerError::internal(span, "complex list construction failed"))?;
            return Ok(Value::ComplexList(Rc::new(RefCell::new(cell))));
        }
        Ok(array_value(data))
    }

    /// Copy logical cells into a contiguous tensor; reject unresolved shifts.
    pub(super) fn tensor_materialize(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor materialize arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = tensor.borrow().shape.clone();
        if tensor.borrow().has_unresolved_edge_shift() {
            return Err(RunnerError::internal(
                span,
                "tensor materialize cannot escape unresolved shifted edges",
            ));
        }
        let data = self.tensor_logical_values(&tensor, span)?;
        tensor_value_like(data, &tensor, shape, span)
    }

    /// Allocating axis concatenation `[axis, p0, ..]`, checked and copied by the shared host
    /// executor in `radix-mir-values`.
    pub(super) fn tensor_concat(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some((axis, peers)) = args.split_first() else {
            return Err(RunnerError::internal(span, "tensor concat arity"));
        };
        let axis = self.tensor_concat_axis(axis, span)?;
        let peers = self.tensor_concat_peers(peers, span)?;
        let guards: Vec<Ref<'_, TensorValue>> = peers.iter().map(|peer| peer.borrow()).collect();
        let borrowed: Vec<&TensorValue> = guards.iter().map(|guard| &**guard).collect();
        let output = concat_axis(&borrowed, axis)
            .map_err(|error| RunnerError::internal(span, error.message()))?;
        Ok(Value::Tensor(Rc::new(RefCell::new(output))))
    }

    /// Allocating per-input axis slice `[axis, index, dy, p0, ..]` of a concat cotangent.
    pub(super) fn tensor_slice_axis(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some((leading, rest)) = args.split_first() else {
            return Err(RunnerError::internal(span, "tensor slice-axis arity"));
        };
        let axis = self.tensor_concat_axis(leading, span)?;
        let Some((index, rest)) = rest.split_first() else {
            return Err(RunnerError::internal(span, "tensor slice-axis arity"));
        };
        let index = self.tensor_concat_axis(index, span)?;
        let Some((source, witnesses)) = rest.split_first() else {
            return Err(RunnerError::internal(span, "tensor slice-axis arity"));
        };
        let source = self.tensor_arg(source, span)?;
        let witnesses = self.tensor_concat_peers(witnesses, span)?;
        let source_borrow = source.borrow();
        let guards: Vec<Ref<'_, TensorValue>> =
            witnesses.iter().map(|peer| peer.borrow()).collect();
        let borrowed: Vec<&TensorValue> = guards.iter().map(|guard| &**guard).collect();
        let output = slice_axis(&source_borrow, &borrowed, axis, index)
            .map_err(|error| RunnerError::internal(span, error.message()))?;
        drop(source_borrow);
        Ok(Value::Tensor(Rc::new(RefCell::new(output))))
    }

    /// One non-negative integer constant operand naming an axis or an input.
    fn tensor_concat_axis(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<usize, RunnerError> {
        match self.eval_operand(operand, span) {
            Ok(Value::Int(value)) => usize::try_from(value).map_err(|_| {
                RunnerError::internal(
                    span,
                    "tensor concat axis and input must be non-negative integer constants",
                )
            }),
            _ => Err(RunnerError::internal(
                span,
                "tensor concat axis and input must be non-negative integer constants",
            )),
        }
    }

    /// Every remaining operand as a tensor, refusing anything else.
    fn tensor_concat_peers(
        &mut self,
        operands: &[MirOperand],
        span: Span,
    ) -> Result<Vec<Rc<RefCell<TensorValue>>>, RunnerError> {
        operands
            .iter()
            .map(|operand| self.tensor_arg(operand, span))
            .collect()
    }

    /// Share an expanded view using list/tensor shape witnesses; reject incompatible shapes.
    pub(super) fn tensor_expand(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, target_shape] = args else {
            return Err(RunnerError::internal(span, "tensor expand arity"));
        };
        let target_shape = match self.eval_operand(target_shape, span)? {
            // Specialization may supply a tensor whose shape witnesses the target extents.
            Value::Tensor(witness) => witness.borrow().shape.clone(),
            _ => self.shape_arg(target_shape, span, ERR_CREA_INVALID_SHAPE)?,
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let borrow = tensor.borrow();
        let view = borrow.expanded_view(target_shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor expanded shape is incompatible with receiver")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Snapshot logical source cells before destination checks/writes, allowing overlapping
    /// aliases. Require equal shapes and a non-edge destination; retain allocation identity.
    /// Writes are not rolled back.
    pub(super) fn tensor_copy_into(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [dest, src] = args else {
            return Err(RunnerError::internal(span, "tensor copy into arity"));
        };
        let dest = self.tensor_arg(dest, span)?;
        let src = self.tensor_arg(src, span)?;
        let values = self.tensor_logical_values(&src, span)?;
        let src_shape = src.borrow().shape.clone();
        let dest_snapshot = dest.borrow().clone();
        if dest_snapshot.shape != src_shape {
            return Err(RunnerError::internal(
                span,
                "tensor copy into shape mismatch",
            ));
        }
        if !dest_snapshot.edge_ops.is_empty() {
            return Err(RunnerError::internal(
                span,
                "tensor copy into destination is a lazy view",
            ));
        }
        for (index, value) in values.into_iter().enumerate() {
            dest_snapshot.set_value_at(index, value).ok_or_else(|| {
                RunnerError::internal(span, "tensor copy into destination layout")
            })?;
        }
        Ok(Value::Unit)
    }

    /// Append an unresolved shift to a shared view; signed offsets must match rank.
    pub(super) fn tensor_shift(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, offsets] = args else {
            return Err(RunnerError::internal(span, "tensor shift arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let offsets = match self.eval_operand(offsets, span)? {
            Value::Array(offsets) | Value::Vector(offsets) => offsets.borrow().clone(),
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor shift offsets are not an array or vector: {other:?}"),
                ));
            }
        };
        let shift = offsets
            .into_iter()
            .map(|offset| match offset {
                Value::Int(offset) => Ok(i128::from(offset)),
                other => Err(RunnerError::internal(
                    span,
                    format!("tensor shift offset is not numerus: {other:?}"),
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut view = tensor.borrow().clone();
        if shift.len() != view.shape.len() {
            return Err(RunnerError::internal(
                span,
                "tensor shift offset rank differs from receiver rank",
            ));
        }
        view.push_edge_shift(crate::tensor_edge::TensorEdgeDescriptor::shifted(shift));
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Resolve an unresolved shift with a builtin/custom policy; fail if none exists.
    pub(super) fn tensor_limes(
        &mut self,
        policy: &MirEdgePolicy,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor edge resolution arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let mut view = tensor.borrow().clone();
        let resolution = match policy {
            MirEdgePolicy::Builtin(policy) => TensorEdgeResolution::Builtin(match policy {
                MirBuiltinEdgePolicy::Clamp => BuiltinEdgePolicy::Clamp,
                MirBuiltinEdgePolicy::Reflect => BuiltinEdgePolicy::Reflect,
                MirBuiltinEdgePolicy::Wrap => BuiltinEdgePolicy::Wrap,
            }),
            MirEdgePolicy::Custom {
                policy_def,
                remap,
                transform,
            } => TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Mir(CustomEdgePolicyId {
                policy_def: *policy_def,
                remap: *remap,
                transform: *transform,
            })),
        };
        if !view.resolve_edge_shift(resolution) {
            return Err(RunnerError::internal(
                span,
                "tensor edge resolution requires an unresolved edge descriptor",
            ));
        }
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }
}
