//! Write-back of projected MIR places through their runtime aggregate handles.
//!
//! Mutable call arguments use this path after a callee returns its copy-out cell,
//! including a `mut` argument that names a by-value closure capture.
//! `FunctionLower` owns all slot/type facts and runtime imports; this module only
//! emits updates for projections whose carrier and runtime operation are known.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCaptureMode, MirPlace, MirProjection,
    Rep, Type, Value, abi, resolve, types,
};

impl FunctionLower<'_, '_> {
    /// Mutate the final cell after reading its container prefix.
    ///
    /// A tensor element read hands back a fresh copy of a register-class element (a vector's
    /// lane list), so after the final write the changed element is stored back into its tensor;
    /// every other container is read by reference and already holds the write.
    pub(super) fn write_projected(
        &mut self,
        place: &MirPlace,
        value: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let Some((last, prefix)) = place.projections.split_last() else {
            return Err(Decline::new("place projection write without projections"));
        };
        let container = MirPlace {
            base: place.base.clone(),
            projections: prefix.to_vec(),
        };
        let container_ty = self.place_type(&container)?;
        let cell_ty = self.place_type(place)?;
        let (handle, handle_rep) = if prefix.is_empty() {
            let (variable, rep) = self.place_slot(&container)?;
            (self.builder.use_var(variable), rep)
        } else {
            self.read_projected(&container)?
        };
        if handle_rep == Rep::ByteRef {
            return Err(Decline::new("write through immutable byte-list carrier"));
        }
        let value = if rep == Rep::Float {
            self.round_float_cell(value, cell_ty)?
        } else {
            value
        };
        let tag = self.cell_tag_value(rep, cell_ty)?;
        match last {
            MirProjection::MatrixCell { row, column } => {
                if handle_rep != Rep::Matrix {
                    return Err(Decline::new("matrix cell write on non-matrix"));
                }
                let index = self.matrix_cell_index(container_ty, *row, *column)?;
                self.matrix_store_cell(handle, index, value, rep)?;
            }
            MirProjection::ComplexPart(part) => {
                if handle_rep != Rep::Complex {
                    return Err(Decline::new("complex part write on non-complex"));
                }
                let format = self
                    .state
                    .input
                    .types
                    .complex_float_format(container_ty.semantic_id())
                    .unwrap_or(radix_types::FloatFormat::F64);
                let (re, im) = match part {
                    radix_mir_core::MirComplexPart::Real => {
                        let im = self
                            .call_runtime(&abi::COMPLEX_IM, &[handle])?
                            .ok_or_else(|| Decline::new("complex im read"))?;
                        (value, im)
                    }
                    radix_mir_core::MirComplexPart::Imag => {
                        let re = self
                            .call_runtime(&abi::COMPLEX_RE, &[handle])?
                            .ok_or_else(|| Decline::new("complex re read"))?;
                        (re, value)
                    }
                };
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                let updated = self
                    .call_runtime(&abi::COMPLEX_NEW, &[re, im, fmt])?
                    .ok_or_else(|| Decline::new("complex update result"))?;
                if container.projections.is_empty() {
                    let (variable, _) = self.place_slot(&container)?;
                    self.builder.def_var(variable, updated);
                } else {
                    self.write_projected(&container, updated, Rep::Complex)?;
                }
            }
            MirProjection::VectorLane(lane) => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("lane of a non-vector"));
                }
                let lane = self.builder.ins().iconst(types::I64, i64::from(*lane));
                self.set_list_element(handle, lane, tag, value, rep)?;
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index)
                if handle_rep == Rep::Map =>
            {
                let (key_ty, _) = self.map_types(container_ty)?;
                let (key, key_rep) = self.element_operand(last_index, key_ty)?;
                let key_tag = self.cell_tag_value(key_rep, key_ty)?;
                self.set_map_entry(handle, key_tag, key, key_rep, tag, value, rep)?;
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index)
                if handle_rep == Rep::Tensor =>
            {
                let (index_val, index_rep) = self.scalar(last_index)?;
                let index = self.integer_index_for_operand(last_index, index_val, index_rep)?;
                let bits = self.element_bits(value, rep)?;
                if self.has_proven_dense_tensor_layout(last, container_ty) {
                    self.call_runtime(
                        &abi::device::TENSOR_SET_INDEX_UNCHECKED,
                        &[handle, index, bits],
                    )?;
                } else {
                    let coordinates = self.tensor_coordinates(handle, container_ty, index)?;
                    self.call_runtime(&abi::device::TENSOR_SET, &[handle, coordinates, tag, bits])?;
                }
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index)
                if handle_rep == Rep::PackedBytes =>
            {
                let (index_val, index_rep) = self.scalar(last_index)?;
                let index = self.integer_index_for_operand(last_index, index_val, index_rep)?;
                let bits = self.element_bits(value, rep)?;
                let byte = self.builder.ins().ireduce(types::I8, bits);
                if self.has_proven_inline_packed_byte_list_layout(last, handle_rep) {
                    self.inline_packed_byte_list_set_unchecked(handle, index, byte)?;
                } else {
                    self.inline_packed_byte_list_set(handle, index, byte)?;
                }
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index) => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("index of a non-list"));
                }
                let (index_val, index_rep) = self.scalar(last_index)?;
                let index = self.integer_index_for_operand(last_index, index_val, index_rep)?;
                if self.has_proven_inline_list_layout(last, handle_rep, container_ty) {
                    let bits = self.element_bits(value, rep)?;
                    self.inline_list_set_unchecked(handle, index, tag, bits)?;
                } else {
                    self.set_list_element(handle, index, tag, value, rep)?;
                }
            }
            MirProjection::Field(name) => {
                if handle_rep != Rep::Record {
                    return Err(Decline::new("field of a non-genus"));
                }
                let (position, _) = self.field_slot(container_ty, *name)?;
                let field = self.state.input.interner.resolve(*name).to_owned();
                self.set_record_field(handle, position, &field, tag, value, rep, true)?;
            }
            MirProjection::SharedCell => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("cell projection of a non-cell"));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.set_list_element(handle, zero, tag, value, rep)?;
            }
            MirProjection::VariantField { variant, field } => {
                if handle_rep != Rep::Record {
                    return Err(Decline::new("variant field of a non-enum"));
                }
                let (position, _) = self.variant_slot_for_type(container_ty, *variant, *field)?;
                let name = self.state.input.interner.resolve(*field).to_owned();
                self.set_record_field(handle, position, &name, tag, value, rep, true)?;
            }
            MirProjection::ClosureCapture {
                environment,
                source,
            } => {
                // A by-value capture is a slot of the closure's environment record,
                // written like a genus field. A shared capture's slot holds its cell,
                // which writes reach through the trailing SharedCell projection.
                if handle_rep != Rep::Record {
                    return Err(Decline::new("capture of a non-environment"));
                }
                let (position, _, mode) = self.capture_slot(*environment, *source)?;
                if mode == MirCaptureMode::Shared {
                    return Err(crate::lower::decline_not_yet!(
                        "write_over_a_shared_capture_s_cell",
                        "write over a shared capture's cell"
                    ));
                }
                let name = self.capture_name(*environment, position)?;
                self.set_record_field(handle, position, &name, tag, value, rep, true)?;
            }
        }
        if self.element_read_copies(&container)? {
            self.write_projected(&container, handle, handle_rep)?;
        }
        Ok(())
    }

    /// Whether reading `place` yields a copy rather than the stored aggregate: a vector element
    /// of a tensor, read through a linear index into the bridge.
    fn element_read_copies(&self, place: &MirPlace) -> Lowered<bool> {
        let Some((MirProjection::Index(_) | MirProjection::ProvenIndex(_), prefix)) =
            place.projections.split_last()
        else {
            return Ok(false);
        };
        let parent = MirPlace {
            base: place.base.clone(),
            projections: prefix.to_vec(),
        };
        let parent_ty = self.place_type(&parent)?;
        Ok(matches!(
            resolve(self.state.input.types, parent_ty.semantic_id()),
            Type::Tensor(..)
        ))
    }

    /// The coordinate list of a row-major linear index into a tensor of statically known rank:
    /// the bridge stores elements by coordinates, while a projection carries one linear index.
    fn tensor_coordinates(
        &mut self,
        handle: Value,
        tensor_ty: super::MirType,
        index: Value,
    ) -> Lowered<Value> {
        let Type::Tensor(_, shape) = resolve(self.state.input.types, tensor_ty.semantic_id())
        else {
            return Err(Decline::new("tensor element write of a non-tensor"));
        };
        let rank = match self.state.input.types.get_index(*shape) {
            radix_types::IndexExpr::Tuple(dims) => dims.len(),
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::Param(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::LengthRange { .. }
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Scale { .. }
            | radix_types::IndexExpr::Divide { .. }
            | radix_types::IndexExpr::Add { .. }
            | radix_types::IndexExpr::Subtract { .. } => 1,
            radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
                return Err(Decline::new("tensor element write of an unknown rank"));
            }
        };
        let mut coordinates = Vec::with_capacity(rank);
        let mut rest = index;
        for axis in (0..rank).rev() {
            if axis == 0 {
                coordinates.push(rest);
                break;
            }
            let axis_index = self.builder.ins().iconst(
                types::I32,
                i64::try_from(axis)
                    .map_err(|_| crate::lower::decline_not_yet!("tensor_axis", "tensor axis"))?,
            );
            let extent = self
                .call_runtime(&abi::device::TENSOR_EXTENT, &[handle, axis_index])?
                .ok_or_else(|| Decline::new("tensor extent result"))?;
            // A zero extent has no element to write; the store traps on the bounds check.
            let zero = self.builder.ins().iconst(types::I64, 0);
            let empty = self.builder.ins().icmp(IntCC::Equal, extent, zero);
            let one = self.builder.ins().iconst(types::I64, 1);
            let divisor = self.builder.ins().select(empty, one, extent);
            coordinates.push(self.builder.ins().srem(rest, divisor));
            rest = self.builder.ins().sdiv(rest, divisor);
        }
        coordinates.reverse();
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for coordinate in coordinates {
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, coordinate])?;
        }
        Ok(list)
    }
}
