//! Tensor reads: coordinate reads through edge chains, logical values, escape
//! preparation, and slices.

use super::{
    ERR_ACCIPE_INVALID_INDEX, FxHashMap, LedgerValue, MirOperand, Rc, RefCell, Runner,
    RunnerCustomEdgePolicy, RunnerError, Span, TensorEdgeOp, TensorEdgeResolution,
    TensorInverseMap, TensorValue, Value, coordinate_fits, coordinates_as_i128, custom_edge_error,
    inverse_view_coordinate, resolve_custom_value, tensor_extents, tensor_has_custom_edge,
    tensor_kind, tensor_value_kind, value_needs_tensor_escape_preparation, vector_of_i64,
    vector_to_i64,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Read a zero-based logical ordinal without holding a tensor borrow across MIR callbacks.
    /// Snapshot the layout, not the shared backing. `Ok(None)` means no resolved cell;
    /// `Some(Nil)` is an optional edge payload, not a missing read.
    ///
    /// # Errors
    ///
    /// Propagates residency/download, edge mapping, and callback failures.
    pub(crate) fn tensor_read_at(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        logical_index: usize,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let snapshot = tensor.borrow().clone();
        if !tensor_has_custom_edge(&snapshot) {
            return match snapshot.value_at(logical_index) {
                Some(value) => Ok(Some(value)),
                None => snapshot.take_residency_error().map_or(Ok(None), Err),
            };
        }
        let Some(coordinate) = snapshot.logical_coordinates(logical_index) else {
            return Ok(None);
        };
        self.tensor_read_edge_chain(&snapshot, snapshot.edge_ops.len(), &coordinate, span)
    }

    /// Undo views/shifts newest-first to reach the base layout. Optional edge misses yield
    /// `Some(Nil)`; other failures yield None/errors. Custom remap/transform calls reenter MIR.
    pub(super) fn tensor_read_edge_chain(
        &mut self,
        tensor: &TensorValue,
        operation_count: usize,
        coordinate: &[usize],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        if operation_count == 0 {
            let base = tensor
                .edge_base
                .as_ref()
                .ok_or_else(|| RunnerError::internal(span, "tensor edge base layout is missing"))?;
            let physical = TensorValue::physical_offset_in_layout(
                coordinate,
                &base.shape,
                &base.strides,
                base.offset,
            )
            .ok_or_else(|| RunnerError::internal(span, "tensor edge base offset is invalid"))?;
            return match tensor.read_physical(physical) {
                Some(value) => Ok(Some(value)),
                None => tensor.take_residency_error().map_or(Ok(None), Err),
            };
        }
        let operation = tensor
            .edge_ops
            .get(operation_count - 1)
            .ok_or_else(|| RunnerError::internal(span, "tensor edge operation is missing"))?;
        match operation {
            TensorEdgeOp::View {
                input_shape,
                output_shape,
                inverse,
            } => {
                if !coordinate_fits(coordinate, output_shape) {
                    return Ok(None);
                }
                let mapped =
                    inverse_view_coordinate(coordinate, input_shape, output_shape, inverse)
                        .ok_or_else(|| {
                            RunnerError::internal(span, "tensor edge view mapping is invalid")
                        })?;
                self.tensor_read_edge_chain(tensor, operation_count - 1, &mapped, span)
            }
            TensorEdgeOp::Shift {
                input_shape,
                descriptor,
            } => {
                let extents = tensor_extents(input_shape, span)?;
                let coordinate = coordinates_as_i128(coordinate, span)?;
                match &descriptor.resolution {
                    TensorEdgeResolution::Optional => {
                        let Some(mapped) = crate::tensor_edge::resolve_optional(
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                        ) else {
                            return Ok(Some(Value::Nil));
                        };
                        self.tensor_read_edge_chain(tensor, operation_count - 1, &mapped, span)
                    }
                    TensorEdgeResolution::Builtin(policy) => {
                        let Some(mapped) = crate::tensor_edge::resolve_builtin(
                            *policy,
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                        ) else {
                            return Ok(None);
                        };
                        self.tensor_read_edge_chain(tensor, operation_count - 1, &mapped, span)
                    }
                    TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Mir(policy)) => {
                        let receiver = Value::Struct(
                            policy.policy_def,
                            Rc::new(RefCell::new(FxHashMap::default())),
                        );
                        let runner = RefCell::new(self);
                        let result = resolve_custom_value(
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                            |displaced| {
                                let value = runner.borrow_mut().invoke_runtime_values(
                                    policy.remap,
                                    vec![receiver.clone(), vector_of_i64(displaced)],
                                    span,
                                )?;
                                vector_to_i64(&value, span)
                            },
                            |mapped| {
                                runner
                                    .borrow_mut()
                                    .tensor_read_edge_chain(
                                        tensor,
                                        operation_count - 1,
                                        mapped,
                                        span,
                                    )?
                                    .ok_or_else(|| {
                                        RunnerError::internal(
                                            span,
                                            "resolved tensor edge chain returned no value",
                                        )
                                    })
                            },
                            |displaced, value| {
                                let Some(transform) = policy.transform else {
                                    return Ok(value);
                                };
                                runner.borrow_mut().invoke_runtime_values(
                                    transform,
                                    vec![receiver.clone(), vector_of_i64(displaced), value],
                                    span,
                                )
                            },
                        );
                        result
                            .map(Some)
                            .map_err(|error| custom_edge_error(error, span))
                    }
                    TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Host(_)) => {
                        Err(RunnerError::internal(
                            span,
                            "host bridge custom tensor edge policy on the interpreter route",
                        ))
                    }
                }
            }
        }
    }

    /// Collect shallow cell clones in row-major order, executing custom policies. This is not an
    /// atomic snapshot: callbacks can mutate shared backing. Zero extents or empty backing yield no
    /// cells; rank zero with backing yields one.
    ///
    /// # Errors
    ///
    /// Rejects invalid layouts/backings, missing cells, or overflow; propagates residency/callback
    /// errors.
    pub(crate) fn tensor_logical_values(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let borrow = tensor.borrow();
        if !tensor_has_custom_edge(&borrow) {
            if borrow.has_contiguous_backing_mismatch() {
                return Err(RunnerError::internal(
                    span,
                    "tensor backing-length mismatch",
                ));
            }
            // Only custom callbacks reenter the runner, so ordinary reads can retain the tensor
            // borrow.
            return borrow.logical_values().ok_or_else(|| {
                borrow.host_read_error(|| {
                    RunnerError::internal(span, "tensor logical layout is invalid")
                })
            });
        }
        drop(borrow);
        let snapshot = tensor.borrow().clone();
        let count = snapshot
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor logical shape overflows"))?;
        (0..count)
            .map(|index| {
                self.tensor_read_at(tensor, index, span)?.ok_or_else(|| {
                    RunnerError::internal(span, "resolved tensor edge returned no value")
                })
            })
            .collect()
    }

    /// Prepare tensors for display/host use, copying affected containers. Resolved custom edges
    /// materialize; ordinary views stay shared. Closures/environments are not traversed.
    /// Callers must provide acyclic containers; this is not a general deep copy.
    ///
    /// # Errors
    ///
    /// Rejects unresolved shifts in traversed values; propagates materialization/callback errors.
    pub(crate) fn prepare_tensor_escape(
        &mut self,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if !value_needs_tensor_escape_preparation(&value) {
            return Ok(value);
        }
        match value {
            Value::Tensor(tensor) => {
                let snapshot = tensor.borrow().clone();
                if snapshot.has_unresolved_edge_shift() {
                    return Err(RunnerError::internal(
                        span,
                        "unresolved shifted tensor cannot cross this boundary",
                    ));
                }
                let data = self.tensor_logical_values(&tensor, span)?;
                tensor_value_kind(data, tensor_kind(&tensor), snapshot.shape, span)
            }
            Value::Array(items) => {
                let items = items.borrow().clone();
                let items = items
                    .into_iter()
                    .map(|item| self.prepare_tensor_escape(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            Value::Tuple(items) => items
                .into_iter()
                .map(|item| self.prepare_tensor_escape(item, span))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Tuple),
            Value::Map(items) => {
                let items = items.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (key, item) in items {
                    prepared.insert(key, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Map(Rc::new(RefCell::new(prepared))))
            }
            Value::Ledger(cell) => {
                // Rebuild prepared ledgers in insertion order, not hash-map order.
                let entries = cell
                    .borrow()
                    .iter()
                    .map(|(key, item)| (key.clone(), item.clone()))
                    .collect::<Vec<_>>();
                let mut prepared = LedgerValue::new();
                for (key, item) in entries {
                    prepared.insert(key, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Ledger(Rc::new(RefCell::new(prepared))))
            }
            Value::Record(fields, order) => {
                let fields = fields.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (field, item) in fields {
                    prepared.insert(field, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Record(Rc::new(RefCell::new(prepared)), order))
            }
            Value::Struct(def, fields) => {
                let fields = fields.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (field, item) in fields {
                    prepared.insert(field, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Struct(def, Rc::new(RefCell::new(prepared))))
            }
            Value::EnumVariant(def, fields) => {
                let fields = fields.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (field, item) in fields {
                    prepared.insert(field, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::EnumVariant(def, Rc::new(RefCell::new(prepared))))
            }
            Value::SharedCell(cell) => {
                let value = cell.borrow().clone();
                Ok(Value::SharedCell(Rc::new(RefCell::new(
                    self.prepare_tensor_escape(value, span)?,
                ))))
            }
            Value::Vector(items) => {
                let items = items.borrow().clone();
                let items = items
                    .into_iter()
                    .map(|item| self.prepare_tensor_escape(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Vector(Rc::new(RefCell::new(items))))
            }
            Value::Matrix(matrix) => {
                let mut matrix = matrix.borrow().clone();
                let values = std::mem::take(&mut matrix.data)
                    .into_iter()
                    .map(|item| self.prepare_tensor_escape(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                matrix.data = values;
                Ok(Value::Matrix(Rc::new(RefCell::new(matrix))))
            }
            other => Ok(other),
        }
    }

    /// Share a positive-step axis-zero slice; invalid bounds use the recoverable slice fault.
    pub(super) fn tensor_slice(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let (receiver, start, end, step) = match args {
            [receiver, start, end] => (receiver, start, end, 1_usize),
            [receiver, start, end, step] => {
                let step = self.eval_operand(step, span)?.as_index(span)?;
                (receiver, start, end, step)
            }
            _ => return Err(RunnerError::internal(span, "tensor slice arity")),
        };
        if step == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor slice step must be positive",
            ));
        }
        let tensor = self.tensor_arg(receiver, span)?;
        let start_value = self.eval_operand(start, span)?;
        let end_value = self.eval_operand(end, span)?;
        let bound_value = |value: &Value| -> Result<i128, RunnerError> {
            match value {
                Value::Int(value) => Ok(i128::from(*value)),
                Value::UInt(value) => Ok(i128::from(*value)),
                _ => Err(RunnerError::internal(
                    span,
                    "tensor slice bound is not an integer",
                )),
            }
        };
        let start_wide = bound_value(&start_value)?;
        let end_wide = bound_value(&end_value)?;
        let borrow = tensor.borrow();
        // A packed tensor's axis-0 cut keeps whole rows only at rank >= 2,
        // where the inner row stays untouched; slicing the sole axis of a
        // rank-1 packed tensor crosses row-padding boundaries and fails
        // closed (#2561 Phase 2), matching `TensorValue::sliced_axis_zero`.
        if borrow.data.packed_facts().is_some() && borrow.shape.len() < 2 {
            return Err(RunnerError::internal(
                span,
                "tensor slice view crosses packed row padding",
            ));
        }
        let axis = borrow
            .shape
            .first()
            .copied()
            .and_then(|dimension| usize::try_from(dimension.max(0)).ok())
            .unwrap_or(0);
        let axis_wide = i128::try_from(axis).unwrap_or(i128::MAX);
        if start_wide < 0 || end_wide < 0 || start_wide > end_wide || end_wide > axis_wide {
            let mut error =
                RunnerError::internal_with_issue(span, "", "runner_tensor_accipe_invalid_index");
            error.args = vec![
                ("start".to_owned(), start_wide.to_string()),
                ("end".to_owned(), end_wide.to_string()),
                ("len".to_owned(), axis.to_string()),
            ];
            return Err(error);
        }
        let start = usize::try_from(start_wide)
            .map_err(|_| RunnerError::internal(span, "tensor slice start overflow"))?;
        let end = usize::try_from(end_wide)
            .map_err(|_| RunnerError::internal(span, "tensor slice end overflow"))?;
        let Some(first_stride) = borrow.strides.first().copied() else {
            return Err(RunnerError::internal(
                span,
                "tensor slice requires rank at least one",
            ));
        };
        let length = if start == end {
            0
        } else {
            end.checked_sub(start)
                .and_then(|extent| extent.checked_add(step - 1))
                .map(|extent| extent / step)
                .ok_or_else(|| RunnerError::internal(span, "tensor slice shape overflow"))?
        };
        let mut shape = borrow.shape.clone();
        shape[0] = i64::try_from(length)
            .map_err(|_| RunnerError::internal(span, "tensor slice shape overflow"))?;
        let step_size = step;
        let step = isize::try_from(step_size)
            .map_err(|_| RunnerError::internal(span, "tensor slice step overflow"))?;
        let offset =
            if length == 0 {
                borrow.offset
            } else {
                let start = isize::try_from(start)
                    .map_err(|_| RunnerError::internal(span, "tensor slice offset overflow"))?;
                borrow
                    .offset
                    .checked_add(start.checked_mul(first_stride).ok_or_else(|| {
                        RunnerError::internal(span, "tensor slice offset overflow")
                    })?)
                    .ok_or_else(|| RunnerError::internal(span, "tensor slice offset overflow"))?
            };
        let mut strides = borrow.strides.clone();
        strides[0] = first_stride
            .checked_mul(step)
            .ok_or_else(|| RunnerError::internal(span, "tensor slice stride overflow"))?;
        let mut view = borrow.logical_view(shape, strides, offset).ok_or_else(|| {
            RunnerError::internal(span, "tensor slice view exceeds backing storage")
        })?;
        view.push_edge_view(
            borrow.shape.clone(),
            TensorInverseMap::SliceAxis0 {
                start,
                step: step_size,
            },
        );
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Make a strided view from `[receiver, starts, ends, steps, keeps, inclusives]`. All lists
    /// must match rank, steps must be positive, and bounds must be in range; unlike axis-zero
    /// slicing, bounds are not clamped. False keep flags remove axes. No edge inverse-map entry is
    /// added.
    pub(super) fn tensor_slice_nd(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, starts, ends, steps, keeps, inclusives] = args else {
            return Err(RunnerError::internal(span, "tensor slice-nd arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let starts = self.index_cells_arg(starts, span, ERR_ACCIPE_INVALID_INDEX)?;
        let ends = self.index_cells_arg(ends, span, ERR_ACCIPE_INVALID_INDEX)?;
        let steps = self.index_cells_arg(steps, span, ERR_ACCIPE_INVALID_INDEX)?;
        let keeps = self.bivalens_arg(keeps, span)?;
        let inclusives = self.bivalens_arg(inclusives, span)?;
        let starts = Self::index_cells_i64(&starts, span)?;
        let ends = Self::index_cells_i64(&ends, span)?;
        let steps = Self::index_cells_i64(&steps, span)?;
        let borrow = tensor.borrow();
        let rank = borrow.shape.len();
        if starts.len() != rank
            || ends.len() != rank
            || steps.len() != rank
            || keeps.len() != rank
            || inclusives.len() != rank
        {
            return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
        }
        let mut shape = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        let mut offset = borrow.offset;
        for axis in 0..rank {
            let step = steps[axis];
            if step < 1 {
                return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
            }
            let end_eff = ends[axis]
                .checked_add(i64::from(inclusives[axis]))
                .ok_or_else(|| RunnerError::internal(span, "tensor slice-nd shape overflow"))?;
            let start = starts[axis];
            if start > end_eff || end_eff > borrow.shape[axis] {
                return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
            }
            if !keeps[axis] && start >= borrow.shape[axis] {
                return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
            }
            let step_stride = isize::try_from(step)
                .map_err(|_| RunnerError::internal(span, "tensor slice-nd stride overflow"))?;
            let axis_stride = borrow.strides[axis];
            offset = offset
                .checked_add(
                    isize::try_from(start)
                        .map_err(|_| {
                            RunnerError::internal(span, "tensor slice-nd offset overflow")
                        })?
                        .checked_mul(axis_stride)
                        .ok_or_else(|| {
                            RunnerError::internal(span, "tensor slice-nd stride overflow")
                        })?,
                )
                .ok_or_else(|| RunnerError::internal(span, "tensor slice-nd offset overflow"))?;
            if keeps[axis] {
                let extent = usize::try_from(end_eff - start)
                    .map_err(|_| RunnerError::internal(span, "tensor slice-nd shape overflow"))?
                    .div_ceil(usize::try_from(step).map_err(|_| {
                        RunnerError::internal(span, "tensor slice-nd shape overflow")
                    })?);
                shape.push(
                    i64::try_from(extent).map_err(|_| {
                        RunnerError::internal(span, "tensor slice-nd shape overflow")
                    })?,
                );
                strides.push(axis_stride.checked_mul(step_stride).ok_or_else(|| {
                    RunnerError::internal(span, "tensor slice-nd stride overflow")
                })?);
            }
        }
        // Over packed storage (#2561 Phase 2) a slice keeps its zero-copy
        // invariants only while whole inner rows survive: the last axis must
        // stay kept, full-width and unstepped, since restricting it crosses
        // row-padding boundaries and dropping it changes the innermost row.
        // Outer axes may slice, step, or drop, matching the axis-zero form's
        // `TensorValue::sliced_axis_zero` contract.
        if borrow.data.packed_facts().is_some() {
            let last = rank - 1;
            let last_full = keeps[last]
                && starts[last] == 0
                && steps[last] == 1
                && ends[last].checked_add(i64::from(inclusives[last])) == Some(borrow.shape[last]);
            if !last_full {
                return Err(RunnerError::internal(
                    span,
                    "tensor slice view crosses packed row padding",
                ));
            }
        }
        let view = borrow.logical_view(shape, strides, offset).ok_or_else(|| {
            RunnerError::internal(span, "tensor slice-nd view exceeds backing storage")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }
}
