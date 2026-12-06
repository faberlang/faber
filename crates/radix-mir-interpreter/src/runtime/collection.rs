//! Collection helpers: capacity, map snapshots, indexing, argument decoding,
//! element-count checks, containment, and set algebra.

use radix_runtime_contract::trap::Trap;

use super::{
    ERR_ACCIPE_INVALID_INDEX, ERR_ELEMENT_COUNT_OVERFLOW, IndexExpr, MirCollectionOp, MirOperand,
    MirPlaceBase, MirProjection, MirType, Primitive, Rc, RefCell, Runner, RunnerError, Span,
    TensorValue, Type, TypeId, Value, as_text_str, byte_from_value, index_failure, shape_element,
    tensor_dim_non_negative, tensor_shape_element_count, text_window_outside, values_equal,
    window_bounds, window_failure, window_inside, window_step,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Recover a literal capacity from a place declaration and supported projections. `None` means
    /// no usable bounded-type witness (including non-place operands or missing metadata), not zero
    /// capacity. Returns an error only when a recovered capacity does not fit usize.
    pub(super) fn collection_capacity(
        &self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Option<usize>, RunnerError> {
        let MirOperand::Place(place) = operand else {
            return Ok(None);
        };
        let Some(frame) = self.frames.last() else {
            return Ok(None);
        };
        let slots = &frame.slots;
        let mut ty = match &place.base {
            MirPlaceBase::Local(id) => slots.local_ty(*id),
            MirPlaceBase::Temp(id) => slots.temp_ty(*id),
        };
        let Some(mut ty_id) = ty.take() else {
            return Ok(None);
        };
        for projection in &place.projections {
            let mut payload = ty_id;
            loop {
                payload = self.types.peel_access_marker(payload).1;
                match self.types.get(payload) {
                    Type::Alias(_, inner) => payload = *inner,
                    _ => break,
                }
            }
            ty_id = match projection {
                MirProjection::Field(field) => {
                    let def = match self.types.get(payload) {
                        Type::Struct(def) => *def,
                        Type::Applied(base, _) => match self.types.get(*base) {
                            Type::Struct(def) => *def,
                            _ => return Ok(None),
                        },
                        _ => return Ok(None),
                    };
                    let Some(field_ty) = self
                        .context
                        .struct_fields
                        .get(&def)
                        .and_then(|fields| fields.get(field))
                    else {
                        return Ok(None);
                    };
                    field_ty.semantic_id()
                }
                MirProjection::VariantField { variant, field } => {
                    let Some(field_ty) = self
                        .context
                        .variant_fields
                        .get(variant)
                        .and_then(|fields| fields.get(field))
                    else {
                        return Ok(None);
                    };
                    field_ty.semantic_id()
                }
                MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                    if let Some((_, projected)) = radix_mir::ty::tuple_index_projection(
                        index,
                        MirType::semantic(payload),
                        self.types,
                    )
                    .ok()
                    .flatten()
                    {
                        projected.semantic_id()
                    } else {
                        match radix_mir::ty::index_projection_result_ty(
                            MirType::semantic(payload),
                            self.types,
                        ) {
                            Ok(projected) => projected.semantic_id(),
                            Err(_) => return Ok(None),
                        }
                    }
                }
                MirProjection::SharedCell => payload,
                _ => return Ok(None),
            };
        }
        let capacity = match self.types.get(ty_id) {
            Type::BoundedArray { capacity, .. }
            | Type::BoundedQueue { capacity, .. }
            | Type::BoundedStack { capacity, .. }
            | Type::BoundedBytes { capacity } => *capacity,
            Type::RangedArray {
                max: Some(capacity),
                ..
            } => {
                return usize::try_from(*capacity).map(Some).map_err(|_| {
                    RunnerError::internal(span, "bounded collection capacity does not fit runner")
                });
            }
            _ => return Ok(None),
        };
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity) else {
            return Ok(None);
        };
        usize::try_from(*capacity).map(Some).map_err(|_| {
            RunnerError::internal(span, "bounded collection capacity does not fit runner")
        })
    }

    /// Copy keys/values to an array: map order is unspecified, ledger order is insertion order.
    pub(super) fn eval_map_snapshot(
        &mut self,
        args: &[MirOperand],
        span: Span,
        values: bool,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let label = if values { "values" } else { "keys" };
        let [receiver] = args else {
            return Err(RunnerError::internal(
                span,
                format!("collection {label} arity"),
            ));
        };
        let source_key_ty = if values {
            None
        } else {
            args.first()
                .and_then(|receiver| self.operand_static_type(receiver))
                .and_then(|source| self.map_key_and_value_types(source))
                .map(|(key, _)| key)
                .filter(|key| {
                    self.array_element_type(return_ty.semantic_id())
                        .is_none_or(|element| self.types.equals(*key, element))
                })
        };
        let receiver = self.eval_operand(receiver, span)?;
        match receiver {
            Value::Map(cell) => {
                let mut items = if values {
                    cell.borrow().values().cloned().collect::<Vec<_>>()
                } else {
                    cell.borrow()
                        .keys()
                        .map(|key| {
                            let value = key.to_value();
                            match source_key_ty {
                                Some(ty) => self.restore_key_carrier(value, ty),
                                None => value,
                            }
                        })
                        .collect::<Vec<_>>()
                };
                // Perturb unspecified map order so snapshots do not accidentally promise hash-table
                // order.
                crate::shuffle::shuffle_unordered(&mut items);
                self.list_value_for_type(return_ty.semantic_id(), items, span)
            }
            Value::Ledger(cell) => {
                // Ledgers promise insertion order, so unordered-map shuffling does not apply.
                let items = if values {
                    cell.borrow().values().cloned().collect::<Vec<_>>()
                } else {
                    cell.borrow()
                        .keys()
                        .map(|key| {
                            let value = key.to_value();
                            match source_key_ty {
                                Some(ty) => self.restore_key_carrier(value, ty),
                                None => value,
                            }
                        })
                        .collect::<Vec<_>>()
                };
                self.list_value_for_type(return_ty.semantic_id(), items, span)
            }
            _ => Err(RunnerError::internal(
                span,
                format!("{label} receiver is not map or ledger"),
            )),
        }
    }

    /// Read zero-based indices or copied ranges. Text counts Unicode scalars; tensor indices are
    /// flat logical ordinals. Array ranges here mean bytes, not generic list windows. Cursor reads
    /// acknowledge only the current stepped item; they do not resume the source.
    ///
    /// # Errors
    ///
    /// Rejects invalid carriers, missing keys, bounds/windows/steps, and tensor read errors. Tensor
    /// reads use the value-level reader, not MIR custom callbacks.
    ///
    /// # Panics
    ///
    /// A cursor index of `usize::MAX` overflows its step check when overflow checks are enabled.
    pub(crate) fn collection_index(
        receiver: Value,
        index: &Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match receiver {
            Value::Cursor(cursor) => cursor.index(index.as_index(span)?, span),
            Value::Array(cell) => {
                // Array-backed byte values normalize to bytes windows for later endian conversion.
                if let Some((start, end)) = window_bounds(index, span)? {
                    let bytes = cell
                        .borrow()
                        .iter()
                        .map(|item| byte_from_value(item, span))
                        .collect::<Result<Vec<_>, _>>()?;
                    let Some((start, end)) = window_inside(start, end, bytes.len()) else {
                        return Err(window_failure(
                            RunnerError::trap(span, &Trap::BytesIndexOutOfBounds),
                            start,
                            end,
                            bytes.len(),
                        ));
                    };
                    let step = window_step(index, span)?;
                    return Ok(Value::Bytes(
                        bytes[start..end]
                            .iter()
                            .step_by(step)
                            .copied()
                            .collect::<Vec<_>>()
                            .into(),
                    ));
                }
                let idx = index.as_index(span)?;
                let items = cell.borrow();
                items.get(idx).cloned().ok_or_else(|| {
                    index_failure(
                        RunnerError::trap(span, &Trap::ListIndexOutOfBounds),
                        idx,
                        items.len(),
                    )
                })
            }
            Value::ComplexList(cell) => {
                let idx = index.as_index(span)?;
                let list = cell.borrow();
                list.get(idx).ok_or_else(|| {
                    index_failure(
                        RunnerError::trap(span, &Trap::ListIndexOutOfBounds),
                        idx,
                        list.len(),
                    )
                })
            }
            // Runtime vector lanes use the same checked bounds diagnostic as lists.
            Value::Vector(lanes) => {
                let idx = index.as_index(span)?;
                let lanes = lanes.borrow();
                lanes.get(idx).cloned().ok_or_else(|| {
                    index_failure(
                        RunnerError::trap(span, &Trap::ListIndexOutOfBounds),
                        idx,
                        lanes.len(),
                    )
                })
            }
            Value::Tuple(elems) => {
                let idx = index.as_index(span)?;
                elems.get(idx).cloned().ok_or_else(|| {
                    index_failure(
                        RunnerError::internal(span, "tuple index out of bounds"),
                        idx,
                        elems.len(),
                    )
                })
            }
            Value::Str(text) => {
                // Text windows count Unicode scalars and must be fully in bounds; an empty end
                // window is valid.
                if let Some((start, end)) = window_bounds(index, span)? {
                    let len = text.chars().count();
                    let Some((start, end)) = window_inside(start, end, len) else {
                        return Err(window_failure(
                            RunnerError::internal_with_issue(
                                span,
                                text_window_outside(start, end, len),
                                "runner_text_range_out_of_bounds",
                            )
                            .with_fault_identity(&Trap::TextWindowOutOfBounds { start, end, len }),
                            start,
                            end,
                            len,
                        ));
                    };
                    let step = window_step(index, span)?;
                    let window: String = text
                        .chars()
                        .skip(start)
                        .take(end - start)
                        .step_by(step)
                        .collect();
                    return Ok(Value::Str(window.into()));
                }
                let idx = index.as_index(span)?;
                crate::value::scalar_text_index(&text, idx, span)
                    .map_err(|error| index_failure(error, idx, text.chars().count()))
            }
            Value::Ascii(byte) => {
                if let Some((start, end)) = window_bounds(index, span)? {
                    let Some((start, end)) = window_inside(start, end, 1) else {
                        return Err(window_failure(
                            RunnerError::internal_with_issue(
                                span,
                                text_window_outside(start, end, 1),
                                "runner_text_range_out_of_bounds",
                            )
                            .with_fault_identity(
                                &Trap::TextWindowOutOfBounds { start, end, len: 1 },
                            ),
                            start,
                            end,
                            1,
                        ));
                    };
                    let _ = window_step(index, span)?;
                    let window = if start < end {
                        char::from(byte).to_string()
                    } else {
                        String::new()
                    };
                    return Ok(Value::Str(window.into()));
                }
                let idx = index.as_index(span)?;
                if idx == 0 {
                    Ok(Value::Char(char::from(byte)))
                } else {
                    Err(index_failure(
                        RunnerError::trap(span, &Trap::TextIndexOutOfBounds),
                        idx,
                        1,
                    ))
                }
            }
            Value::Bytes(bytes) => {
                if let Some((start, end)) = window_bounds(index, span)? {
                    let Some((start, end)) = window_inside(start, end, bytes.len()) else {
                        return Err(window_failure(
                            RunnerError::trap(span, &Trap::BytesIndexOutOfBounds),
                            start,
                            end,
                            bytes.len(),
                        ));
                    };
                    let step = window_step(index, span)?;
                    return Ok(Value::Bytes(
                        bytes[start..end]
                            .iter()
                            .step_by(step)
                            .copied()
                            .collect::<Vec<_>>()
                            .into(),
                    ));
                }
                let idx = index.as_index(span)?;
                bytes
                    .get(idx)
                    .map(|byte| Value::Int(i64::from(*byte)))
                    .ok_or_else(|| {
                        index_failure(
                            RunnerError::trap(span, &Trap::BytesIndexOutOfBounds),
                            idx,
                            bytes.len(),
                        )
                    })
            }
            Value::Map(cell) => {
                let key = index.to_key(span)?;
                cell.borrow()
                    .get(&key)
                    .cloned()
                    .ok_or_else(|| RunnerError::trap(span, &Trap::MapMissingKey))
            }
            Value::Ledger(cell) => {
                let key = index.to_key(span)?;
                cell.borrow()
                    .get(&key)
                    .cloned()
                    .ok_or_else(|| RunnerError::trap(span, &Trap::MapMissingKey))
            }
            // This value-level read cannot execute MIR custom edge callbacks.
            Value::Tensor(tensor) => {
                let idx = index.as_index(span)?;
                tensor.borrow().value_at(idx).ok_or_else(|| {
                    tensor.borrow().host_read_error(|| {
                        RunnerError::internal(span, "tensor index out of bounds")
                    })
                })
            }
            _ => Err(RunnerError::internal(span, "index receiver type mismatch")),
        }
    }

    /// Return `Nil` for missing keys or Int-index misses on arrays/text/bytes. Other receivers and
    /// indices keep checked-read behavior; errors are not suppressed generally.
    pub(super) fn optional_collection_index(
        receiver: Value,
        index: &Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Value::Map(cell) = &receiver {
            return Ok(cell
                .borrow()
                .get(&index.to_key(span)?)
                .cloned()
                .unwrap_or(Value::Nil));
        }
        if let Value::Ledger(cell) = &receiver {
            return Ok(cell
                .borrow()
                .get(&index.to_key(span)?)
                .cloned()
                .unwrap_or(Value::Nil));
        }
        let optional_index = match index {
            Value::Int(value) if *value >= 0 => Some(*value as usize),
            Value::Int(_) => None,
            _ => return Self::collection_index(receiver, index, span),
        };
        match receiver {
            Value::Array(cell) => Ok(optional_index
                .and_then(|idx| cell.borrow().get(idx).cloned())
                .unwrap_or(Value::Nil)),
            Value::ComplexList(cell) => Ok(optional_index
                .and_then(|idx| cell.borrow().get(idx))
                .unwrap_or(Value::Nil)),
            Value::Str(text) => Ok(optional_index
                .and_then(|idx| crate::value::scalar_text_index(&text, idx, span).ok())
                .unwrap_or(Value::Nil)),
            Value::Ascii(byte) => Ok(optional_index
                .and_then(|idx| (idx == 0).then_some(Value::Char(char::from(byte))))
                .unwrap_or(Value::Nil)),
            Value::Bytes(bytes) => Ok(optional_index
                .and_then(|idx| bytes.get(idx).copied())
                .map_or(Value::Nil, |byte| Value::Int(i64::from(byte)))),
            other => Self::collection_index(other, index, span),
        }
    }

    /// Require a Tensor; return its shared cell without copying backing.
    pub(super) fn tensor_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Rc<RefCell<TensorValue>>, RunnerError> {
        match self.eval_operand(operand, span)? {
            Value::Tensor(cell) => Ok(cell),
            other => Err(RunnerError::internal(
                span,
                format!("tensor receiver type mismatch: {other:?}"),
            )),
        }
    }

    /// Snapshot Array values shallowly; nested sharing survives.
    pub(super) fn array_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        match self.eval_operand(operand, span)? {
            Value::Array(cell) => Ok(cell.borrow().clone()),
            Value::ComplexList(cell) => Ok(cell.borrow().to_values()),
            other => Err(RunnerError::internal(
                span,
                format!("tensor lista argument type mismatch: {other:?}"),
            )),
        }
    }

    /// Require non-negative Int dimensions; negatives use the supplied message.
    pub(super) fn shape_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
        negative_message: &'static str,
    ) -> Result<Vec<i64>, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        let Value::Array(cell) = &value else {
            return Err(RunnerError::internal(
                span,
                format!("tensor lista argument type mismatch: {value:?}"),
            ));
        };
        // Map borrowed cells directly rather than clone the whole Value vector.
        cell.borrow()
            .iter()
            .map(|value| shape_element(value, span, negative_message))
            .collect()
    }

    /// Validate Int index cells like `shape_arg`, retaining the list to avoid an extent allocation.
    pub(super) fn index_cells_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
        negative_message: &'static str,
    ) -> Result<Rc<RefCell<Vec<Value>>>, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        let Value::Array(cell) = value else {
            return Err(RunnerError::internal(
                span,
                format!("tensor lista argument type mismatch: {value:?}"),
            ));
        };
        for element in cell.borrow().iter() {
            shape_element(element, span, negative_message)?;
        }
        Ok(cell)
    }

    /// Revalidate and copy index cells to i64 coordinates.
    pub(super) fn index_cells_i64(
        cells: &Rc<RefCell<Vec<Value>>>,
        span: Span,
    ) -> Result<Vec<i64>, RunnerError> {
        cells
            .borrow()
            .iter()
            .map(|value| shape_element(value, span, ERR_ACCIPE_INVALID_INDEX))
            .collect()
    }

    /// Read Int extents; negative dimensions carry `size_lift_negative` and the bad value.
    pub(super) fn conversion_shape_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Vec<i64>, RunnerError> {
        self.array_arg(operand, span)?
            .into_iter()
            .map(|value| match value {
                Value::Int(dim) if tensor_dim_non_negative(dim) => Ok(dim),
                Value::Int(dim) => {
                    let mut error = RunnerError::internal_with_issue(
                        span,
                        radix_runtime_contract::trap::text::size_lift_negative(dim),
                        "size_lift_negative",
                    );
                    error.args = vec![("value".to_owned(), dim.to_string())];
                    Err(error)
                }
                other => Err(RunnerError::internal(
                    span,
                    format!("tensor shape element is not integer: {other:?}"),
                )),
            })
            .collect()
    }

    /// Require a representable shape product equal to the backing length. The list-to-tensor
    /// conversion message selects a recoverable conversion error with expected/actual counts; other
    /// mismatches are internal errors.
    pub(super) fn ensure_tensor_element_count(
        shape: &[i64],
        actual: usize,
        span: Span,
        message: &'static str,
    ) -> Result<(), RunnerError> {
        match tensor_shape_element_count(shape) {
            Some(expected) if expected == actual => Ok(()),
            Some(expected)
                if message
                    == radix_mir::list_tensor_conversion::LIST_TO_TENSOR_STRUCTA_COUNT_MSG =>
            {
                // A failed list-to-tensor conversion needs the recoverable code, not an internal
                // reshape error.
                let mut error = RunnerError::conversion_with_issue(
                    span,
                    radix_runtime_contract::tensor::tensor_conversion_count_mismatch(
                        expected, actual,
                    ),
                    crate::RUNNER_CONVERSION_LENGTH_MISMATCH,
                );
                error.args = vec![
                    ("expected".to_owned(), expected.to_string()),
                    ("actual".to_owned(), actual.to_string()),
                ];
                Err(error)
            }
            Some(_) => Err(RunnerError::internal(span, message)),
            None => Err(RunnerError::internal(span, ERR_ELEMENT_COUNT_OVERFLOW)),
        }
    }

    /// Widen Ascii to Str for text/Option<text> only.
    pub(super) fn widen_declared_textus(&self, declared: TypeId, value: Value) -> Value {
        let declared = match self.types.get(declared) {
            Type::Option(inner) => *inner,
            _ => declared,
        };
        match value {
            Value::Ascii(byte)
                if matches!(self.types.get(declared), Type::Primitive(Primitive::String)) =>
            {
                Value::Str(char::from(byte).to_string().into())
            }
            other => other,
        }
    }

    /// Test array equality, set/map/ledger keys, or text substrings; incompatible carriers fail.
    pub(super) fn collection_contains(
        receiver: Value,
        needle: Value,
        span: Span,
    ) -> Result<bool, RunnerError> {
        match receiver {
            Value::Array(cell) => Ok(cell.borrow().iter().any(|item| values_equal(item, &needle))),
            Value::ComplexList(cell) => {
                let list = cell.borrow();
                Ok((0..list.len()).any(|index| {
                    list.get(index)
                        .is_some_and(|item| values_equal(&item, &needle))
                }))
            }
            Value::Set(cell) => Ok(cell.borrow().contains(&needle.to_key(span)?)),
            Value::Map(cell) => Ok(cell.borrow().contains_key(&needle.to_key(span)?)),
            Value::Ledger(cell) => Ok(cell.borrow().contains_key(&needle.to_key(span)?)),
            text @ (Value::Str(_) | Value::Ascii(_)) => {
                let (Some(text), Some(needle)) = (as_text_str(text), as_text_str(needle)) else {
                    return Err(RunnerError::internal(span, "contains needle is not textus"));
                };
                Ok(text.contains(needle.as_str()))
            }
            _ => Err(RunnerError::internal(
                span,
                "contains receiver type mismatch",
            )),
        }
    }

    /// Snapshot sets for fresh algebra results or subset/superset tests; do not mutate inputs.
    pub(super) fn eval_set_algebra(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "set algebra arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        if matches!(
            op,
            MirCollectionOp::IsSubset
                | MirCollectionOp::IsSuperset
                | MirCollectionOp::IsStrictSubset
                | MirCollectionOp::IsStrictSuperset
        ) && matches!(left, Value::Tuple(_))
        {
            return self.interval_inclusion(op, &left, &right, span);
        }
        let (Value::Set(left_cell), Value::Set(right_cell)) = (left, right) else {
            return Err(RunnerError::internal(
                span,
                "set algebra requires copia operands",
            ));
        };
        let left = left_cell.borrow().clone();
        let right = right_cell.borrow().clone();
        match op {
            MirCollectionOp::Union => {
                let mut out = left.clone();
                out.extend(right.iter().cloned());
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::Intersection => {
                let out = left.intersection(&right).cloned().collect();
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::Difference => {
                let out = left.difference(&right).cloned().collect();
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::SymmetricDifference => {
                let out = left.symmetric_difference(&right).cloned().collect();
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::IsSubset => Ok(Value::Bool(left.is_subset(&right))),
            MirCollectionOp::IsSuperset => Ok(Value::Bool(left.is_superset(&right))),
            MirCollectionOp::IsStrictSubset => Ok(Value::Bool(
                left.len() < right.len() && left.is_subset(&right),
            )),
            MirCollectionOp::IsStrictSuperset => Ok(Value::Bool(
                left.len() > right.len() && left.is_superset(&right),
            )),
            _ => Err(RunnerError::not_yet(span, &format!("set algebra {op:?}"))),
        }
    }
}
