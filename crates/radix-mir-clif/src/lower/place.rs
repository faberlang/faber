//! Write-back of projected MIR places through their runtime aggregate handles.
//!
//! Mutable call arguments use this path after a callee returns its copy-out cell,
//! including a `mut` argument that names a by-value closure capture.
//! `FunctionLower` owns all slot/type facts and runtime imports; this module only
//! emits updates for projections whose carrier and runtime operation are known.

use super::{
    Decline, FunctionLower, InstBuilder, Lowered, MemFlagsData, MirCaptureMode, MirPlace,
    MirProjection, Rep, Value, abi, types,
};

impl FunctionLower<'_, '_> {
    /// Mutate the final cell after reading its container prefix.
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
        let value = if rep == Rep::Float {
            self.round_float_cell(value, cell_ty)?
        } else {
            value
        };
        let tag = self.cell_tag_value(rep, cell_ty)?;
        let bits = self.element_bits(value, rep);
        match last {
            MirProjection::MatrixCell { row, column } => {
                let index = self.matrix_cell_index(container_ty, *row, *column)?;
                self.call_runtime(&abi::LIST_SET, &[handle, index, tag, bits])?;
            }
            MirProjection::VectorLane(lane) => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("lane of a non-vector"));
                }
                let lane = self.builder.ins().iconst(types::I64, i64::from(*lane));
                self.call_runtime(&abi::LIST_SET, &[handle, lane, tag, bits])?;
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index)
                if handle_rep == Rep::Map =>
            {
                let (key_ty, _) = self.map_types(container_ty)?;
                let (key, key_rep) = self.element_operand(last_index, key_ty)?;
                let key_tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                self.call_runtime(&abi::MAP_SET, &[handle, key_tag, key, tag, bits])?;
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index) => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("index of a non-list"));
                }
                let (index, index_rep) = self.scalar(last_index)?;
                let index = self.integer_index(index, index_rep)?;
                if let Some(cell_abi) = self.direct_list_cell(last, handle_rep, container_ty) {
                    let cell = self
                        .call_runtime(cell_abi, &[handle, index])?
                        .ok_or_else(|| Decline::new("typed list cell result"))?;
                    self.builder.ins().store(MemFlagsData::new(), bits, cell, 0);
                } else {
                    self.call_runtime(&abi::LIST_SET, &[handle, index, tag, bits])?;
                }
            }
            MirProjection::Field(name) => {
                if handle_rep != Rep::Record {
                    return Err(Decline::new("field of a non-genus"));
                }
                let (position, _) = self.field_slot(container_ty, *name)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                let field = self.state.input.interner.resolve(*name).to_owned();
                let field = self.text_literal(field.as_bytes())?;
                self.call_runtime(&abi::RECORD_SET, &[handle, position, field, tag, bits])?;
            }
            MirProjection::SharedCell => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("cell projection of a non-cell"));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::LIST_SET, &[handle, zero, tag, bits])?;
            }
            MirProjection::VariantField { variant, field } => {
                if handle_rep != Rep::Record {
                    return Err(Decline::new("variant field of a non-enum"));
                }
                let (position, _) = self.variant_slot_for_type(container_ty, *variant, *field)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                let name = self.state.input.interner.resolve(*field).to_owned();
                let name = self.text_literal(name.as_bytes())?;
                self.call_runtime(&abi::RECORD_SET, &[handle, position, name, tag, bits])?;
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
                    return Err(Decline::new("write over a shared capture's cell"));
                }
                let name = self.capture_name(*environment, position)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("capture index"))?,
                );
                let name = self.text_literal(name.as_bytes())?;
                self.call_runtime(&abi::RECORD_SET, &[handle, position, name, tag, bits])?;
            }
        }
        Ok(())
    }
}
