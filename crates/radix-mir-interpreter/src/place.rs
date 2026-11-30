//! Place reads and writes: locals, temps, base places, projections, and proven
//! collection indexes.

use radix_runtime_contract::trap::Trap;

use super::{
    Host, MirLocalId, MirPlace, MirPlaceBase, MirProjection, MirTempId, MirValueId, Runner,
    RunnerError, Span, Value, round_f64_to_f32, value, write_slot,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Read a place in the active frame, following aliases and projections; no active frame is an
    /// internal error. The returned carrier may retain shared storage with its source.
    #[inline]
    pub(crate) fn read_place(
        &mut self,
        place: &MirPlace,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let frame = self
            .frames
            .len()
            .checked_sub(1)
            .ok_or_else(|| RunnerError::internal(span, "no active frame"))?;
        self.read_place_at(frame, place, span)
    }

    /// `Self::read_place` against an explicit frame: write-backs and other
    /// cross-frame helpers resolve places in the caller, not the top frame.
    #[inline]
    pub(crate) fn read_place_at(
        &mut self,
        frame_index: usize,
        place: &MirPlace,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let mut value = self.read_base_place(frame_index, &place.base, span)?;
        // PERF: index loop; the projection iterator paid a `next` call per step.
        let projections = &place.projections;
        let mut index = 0;
        while index < projections.len() {
            let Some(projection) = projections.get(index) else {
                break;
            };
            value = self.project(value, projection, span)?;
            index += 1;
        }
        Ok(value)
    }

    /// Store into the active frame, rebuilding projected parents as needed. Aliases, register
    /// copying, and bare-f32 narrowing are applied at the eventual base store.
    #[inline]
    pub(crate) fn write_place(
        &mut self,
        place: &MirPlace,
        value: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        let frame = self
            .frames
            .len()
            .checked_sub(1)
            .ok_or_else(|| RunnerError::internal(span, "no active frame"))?;
        self.write_place_at(frame, place, value, span)
    }

    /// `Self::write_place` against an explicit frame. Caller aliases and
    /// the store-side f32 rounding live in `Self::write_base_place`, so a
    /// write-back into a caller local that is itself a `mut` alias keeps
    /// resolving and narrowing like any other store.
    pub(crate) fn write_place_at(
        &mut self,
        frame_index: usize,
        place: &MirPlace,
        value: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        self.write_projections_at(frame_index, &place.base, &place.projections, value, span)
    }

    /// PERF: the projected-write walk recurses on projection slices instead of
    /// rebuilding a parent `MirPlace` (one `Vec` clone) per nesting level.
    pub(crate) fn write_projections_at(
        &mut self,
        frame_index: usize,
        base: &MirPlaceBase,
        projections: &[MirProjection],
        value: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        let Some(last) = projections.len().checked_sub(1) else {
            return self.write_base_place(frame_index, base, value, span);
        };
        // `last` came from `len - 1`, so both slices are in range.
        let parent = &projections[..last];
        let projection = &projections[last];
        let mut current = self.read_projections_at(frame_index, base, parent, span)?;
        current = self.project_write(current, projection, value, span)?;
        self.write_projections_at(frame_index, base, parent, current, span)
    }

    /// `read_place_at` split so the projected-write walk can read a parent
    /// prefix without rebuilding a `MirPlace`.
    pub(crate) fn read_projections_at(
        &mut self,
        frame_index: usize,
        base: &MirPlaceBase,
        projections: &[MirProjection],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let mut value = self.read_base_place(frame_index, base, span)?;
        let mut index = 0;
        while index < projections.len() {
            let Some(projection) = projections.get(index) else {
                break;
            };
            value = self.project(value, projection, span)?;
            index += 1;
        }
        Ok(value)
    }

    /// Follow caller aliases to the owning base, then narrow floats/copy register-class storage
    /// before replacing a declared slot. This is not the general implicit integer-policy check;
    /// conversion/store metadata drives that work in `store.rs`.
    #[inline]
    pub(crate) fn write_base_place(
        &mut self,
        frame_index: usize,
        base: &MirPlaceBase,
        value: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        // PERF: most frames take no mutable-reference parameters; skip the
        // alias hash lookup entirely when the table is empty.
        if let MirPlaceBase::Local(id) = base
            && self
                .frames
                .get(frame_index)
                .is_some_and(|frame| !frame.aliases.is_empty())
        {
            let alias = self
                .frames
                .get(frame_index)
                .and_then(|frame| frame.aliases.get(id))
                .cloned();
            if let Some(alias) = alias {
                return self.write_base_place(alias.frame, &alias.base, value, span);
            }
        }
        let frame = self
            .frames
            .get_mut(frame_index)
            .ok_or_else(|| RunnerError::internal(span, "no active frame"))?;
        // A value has no width until it is stored: a float stored into a bare
        // `f32` cell rounds to the nearest binary32 (ties to even).
        let narrows_to_f32 = matches!(value, Value::Float(_))
            && match base {
                MirPlaceBase::Local(id) => frame.slots.local_is_f32(*id),
                MirPlaceBase::Temp(id) => frame.slots.temp_is_f32(*id),
            };
        let value = match value {
            Value::Float(v) if narrows_to_f32 => {
                // Storing in an f32 cell must round to binary32.
                Value::Float(f64::from(round_f64_to_f32(v)))
            }
            other => other,
        };
        // A register-class store owns its storage: a
        // vector or matrix written into a slot is copied, so `b ← a` never
        // aliases the source's lanes.
        let value = value.copied_register_class();
        match base {
            MirPlaceBase::Local(id) => {
                write_slot(&mut frame.locals, id.0 as usize, value, span, "local")?;
            }
            MirPlaceBase::Temp(id) => {
                write_slot(&mut frame.temps, id.0 as usize, value, span, "temp")?;
            }
        }
        Ok(())
    }

    /// An element read the checker proved in range (`ProvenIndex`):
    /// `0 <= index` and `index <` the list's live length or the
    /// tensor's extent. The list read builds no bounds fault and a dense
    /// tensor read skips the logical-extent comparison; a proof that turns out
    /// wrong is a compiler bug (a Rust panic for a list, the storage's own
    /// miss for a tensor), never a silent wrong read. Text, windows, maps,
    /// cursors, bytes and vector lanes keep the checked read: the scalar
    /// lookup of a text has no separate length test to omit.
    pub(crate) fn collection_index_proven(
        receiver: Value,
        index: &Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(at) = crate::value::proven_position(index) else {
            return Self::collection_index(receiver, index, span);
        };
        match receiver {
            Value::Array(cell) => Ok(cell.borrow()[at].clone()),
            Value::ComplexList(cell) => cell.borrow().get(at).ok_or_else(|| {
                RunnerError::internal(span, "proven complex list index out of bounds")
            }),
            Value::Tensor(tensor) => tensor
                .borrow()
                .value_at_proven(at)
                .ok_or_else(|| RunnerError::internal(span, "tensor index out of bounds")),
            other => Self::collection_index(other, index, span),
        }
    }

    /// Replace one projected element/field and return its parent carrier for write-back. Checked
    /// projections diagnose carrier/bounds mismatches; proven list writes deliberately trust the
    /// upstream range proof and panic if it is wrong. Shared captures keep their environment/cell
    /// identity, while stores into shared register-class cells still copy the assigned lanes.
    pub(crate) fn project_write(
        &mut self,
        value: Value,
        projection: &radix_mir::MirProjection,
        assigned: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // An element, field or entry store owns its storage: a register-class vector or matrix
        // is copied, so two slots never share lanes. Scalars pass through untouched.
        let assigned = assigned.copied_register_class();
        match projection {
            // A proven list element write: the checker showed
            // `0 <= index < live length`, so the slot is written without the
            // negative and past-the-end tests. A wrong proof is a compiler
            // bug and panics in the slice index, never a silent wrong write.
            // Every other receiver keeps the checked write below (a tensor
            // store has no separate extent test to omit).
            radix_mir::MirProjection::ProvenIndex(index) if matches!(value, Value::Array(_)) => {
                let index = self.eval_operand(index, span)?;
                let Some(at) = value::proven_position(&index) else {
                    return Err(RunnerError::trap(span, &Trap::NegativeIndex));
                };
                let Value::Array(cell) = value else {
                    return Err(RunnerError::internal(span, "index write on non-array"));
                };
                cell.borrow_mut()[at] = assigned;
                Ok(Value::Array(cell))
            }
            radix_mir::MirProjection::Index(index)
            | radix_mir::MirProjection::ProvenIndex(index) => {
                let index = self.eval_operand(index, span)?;
                match value {
                    Value::Array(cell) => {
                        let idx = index.as_index(span)?;
                        {
                            let mut borrow = cell.borrow_mut();
                            let slot = borrow.get_mut(idx).ok_or_else(|| {
                                RunnerError::trap(span, &Trap::ListIndexOutOfBounds)
                            })?;
                            *slot = assigned;
                        }
                        Ok(Value::Array(cell))
                    }
                    Value::ComplexList(cell) => {
                        let idx = index.as_index(span)?;
                        {
                            let mut list = cell.borrow_mut();
                            if idx >= list.len() {
                                return Err(RunnerError::trap(span, &Trap::ListIndexOutOfBounds));
                            }
                            if !list.set(idx, &assigned) {
                                return Err(RunnerError::internal(
                                    span,
                                    "complex list index write expects complex value",
                                ));
                            }
                        }
                        Ok(Value::ComplexList(cell))
                    }
                    Value::Vector(lanes) => {
                        let idx = index.as_index(span)?;
                        {
                            let mut borrow = lanes.borrow_mut();
                            let slot = borrow.get_mut(idx).ok_or_else(|| {
                                RunnerError::trap(span, &Trap::ListIndexOutOfBounds)
                            })?;
                            *slot = assigned;
                        }
                        Ok(Value::Vector(lanes))
                    }
                    Value::Map(cell) => {
                        let key = index.to_key(span)?;
                        cell.borrow_mut().insert(key, assigned);
                        Ok(Value::Map(cell))
                    }
                    Value::Ledger(cell) => {
                        let key = index.to_key(span)?;
                        cell.borrow_mut().insert(key, assigned);
                        Ok(Value::Ledger(cell))
                    }
                    // A device-form kernel stores through a tensor place with one scalar
                    // linear index (`_1[%2] = v`); the tensor handle is shared, so the
                    // write lands in the caller's storage.
                    Value::Tensor(cell) => {
                        let idx = index.as_index(span)?;
                        cell.borrow().set_value_at(idx, assigned).ok_or_else(|| {
                            RunnerError::internal(span, "tensor index out of bounds")
                        })?;
                        Ok(Value::Tensor(cell))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "index write on non-array or non-map",
                    )),
                }
            }
            radix_mir::MirProjection::Field(field) => match value {
                Value::Record(cell, order) => {
                    cell.borrow_mut().insert(*field, assigned);
                    Ok(Value::Record(cell, order))
                }
                Value::Struct(def, cell) => {
                    cell.borrow_mut().insert(*field, assigned);
                    Ok(Value::Struct(def, cell))
                }
                _ => Err(RunnerError::internal(
                    span,
                    "field write on non-record aggregate",
                )),
            },
            radix_mir::MirProjection::VariantField { variant, field } => match value {
                Value::EnumVariant(def, cell) if def == *variant => {
                    cell.borrow_mut().insert(*field, assigned);
                    Ok(Value::EnumVariant(def, cell))
                }
                _ => Err(RunnerError::internal(span, "variant field write mismatch")),
            },
            radix_mir::MirProjection::VectorLane(lane) => match value {
                Value::Vector(lanes) => {
                    {
                        let mut borrow = lanes.borrow_mut();
                        let Some(slot) = borrow.get_mut(usize::from(*lane)) else {
                            return Err(RunnerError::internal(
                                span,
                                "vector lane write out of bounds",
                            ));
                        };
                        *slot = assigned;
                    }
                    Ok(Value::Vector(lanes))
                }
                _ => Err(RunnerError::internal(span, "vector lane write base")),
            },
            radix_mir::MirProjection::MatrixCell { row, column } => match value {
                Value::Matrix(matrix) => {
                    {
                        let mut borrow = matrix.borrow_mut();
                        let Some(slot) = borrow.cell_mut(*row, *column) else {
                            return Err(RunnerError::internal(
                                span,
                                "matrix cell write out of bounds",
                            ));
                        };
                        *slot = assigned;
                    }
                    Ok(Value::Matrix(matrix))
                }
                _ => Err(RunnerError::internal(span, "matrix cell write base")),
            },
            radix_mir::MirProjection::ComplexPart(part) => match (value, assigned) {
                (Value::Complex(re, im), Value::Float(new_val)) => match part {
                    radix_mir::MirComplexPart::Real => Ok(Value::Complex(new_val, im)),
                    radix_mir::MirComplexPart::Imag => Ok(Value::Complex(re, new_val)),
                },
                _ => Err(RunnerError::internal(
                    span,
                    "complex part write base or value",
                )),
            },
            radix_mir::MirProjection::SharedCell => match value {
                Value::SharedCell(cell) => {
                    // A cell stores for one binding shared with closures; the
                    // assigned register-class value must still be its own
                    // storage, or a source's lanes would
                    // alias the captured binding.
                    *cell.borrow_mut() = assigned.copied_register_class();
                    Ok(Value::SharedCell(cell))
                }
                _ => Err(RunnerError::internal(
                    span,
                    "shared cell write base is not a cell",
                )),
            },
            // Store through the environment's shared map. This also keeps a
            // re-stored `SharedCell` capture unchanged while making value-slot
            // writes visible to subsequent reads of the closure environment.
            radix_mir::MirProjection::ClosureCapture {
                environment,
                source,
            } => {
                let Value::ClosureEnvironment(value_environment, cell) = value else {
                    return Err(RunnerError::internal(
                        span,
                        "closure capture projection base is not an environment",
                    ));
                };
                if value_environment != *environment {
                    return Err(RunnerError::internal(
                        span,
                        "closure capture environment mismatch",
                    ));
                }
                let Some(metadata) = self.context.closure_environments.get(environment) else {
                    return Err(RunnerError::internal(
                        span,
                        "closure capture metadata is missing",
                    ));
                };
                let Some(name) = metadata
                    .captures
                    .iter()
                    .find(|capture| capture.source == *source)
                    .map(|capture| capture.name)
                else {
                    return Err(RunnerError::internal(
                        span,
                        "closure capture source is missing",
                    ));
                };
                cell.borrow_mut().insert(name, assigned);
                Ok(Value::ClosureEnvironment(value_environment, cell))
            }
        }
    }

    // Test-only accessor: production reads go through `read_place`, which
    // resolves the current frame uniformly.
    #[cfg(test)]
    pub(crate) fn read_local(&self, id: MirLocalId, span: Span) -> Result<Value, RunnerError> {
        let frame = self
            .frames
            .len()
            .checked_sub(1)
            .ok_or_else(|| RunnerError::internal(span, "no active frame"))?;
        self.read_local_at(frame, id, span)
    }

    /// Read a specific frame's local, recursively following parameter aliases. An absent frame,
    /// ID hole, or unwritten slot is an error; a present unit value is an initialized slot.
    #[inline]
    pub(crate) fn read_local_at(
        &self,
        frame_index: usize,
        id: MirLocalId,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let alias = self
            .frames
            .get(frame_index)
            .and_then(|frame| frame.aliases.get(&id))
            .cloned();
        if let Some(alias) = alias {
            return self.read_base_place(alias.frame, &alias.base, span);
        }
        self.frames
            .get(frame_index)
            .and_then(|frame| frame.locals.get(id.0 as usize))
            .and_then(|slot| slot.as_ref())
            .cloned()
            .ok_or_else(|| RunnerError::internal(span, format!("uninitialized local l{}", id.0)))
    }

    /// Read an unprojected caller/current-frame base; locals can alias, temporaries cannot.
    #[inline]
    pub(crate) fn read_base_place(
        &self,
        frame_index: usize,
        base: &MirPlaceBase,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match base {
            MirPlaceBase::Local(id) => self.read_local_at(frame_index, *id, span),
            MirPlaceBase::Temp(id) => self
                .frames
                .get(frame_index)
                .and_then(|frame| frame.temps.get(id.0 as usize))
                .and_then(|slot| slot.as_ref())
                .cloned()
                .ok_or_else(|| {
                    RunnerError::internal(span, format!("uninitialized temp t{}", id.0))
                }),
        }
    }

    /// Clone an initialized temporary in the active frame; absent/unwritten IDs are errors.
    #[inline]
    pub(crate) fn read_temp(&self, id: MirTempId, span: Span) -> Result<Value, RunnerError> {
        self.frames
            .last()
            .and_then(|frame| frame.temps.get(id.0 as usize))
            .and_then(|slot| slot.as_ref())
            .cloned()
            .ok_or_else(|| RunnerError::internal(span, format!("uninitialized temp t{}", id.0)))
    }

    /// Retrieve a cached computed value. Validation restricts legal value-ID reads to their
    /// defining block; this lookup is not a dominance or initialization analysis.
    #[inline]
    pub(crate) fn read_value(&self, id: MirValueId, span: Span) -> Result<Value, RunnerError> {
        self.frames
            .last()
            .and_then(|frame| frame.values.get(&id))
            .cloned()
            .ok_or_else(|| RunnerError::internal(span, format!("uninitialized value v{}", id.0)))
    }
}
