//! Container, record, complex, and tensor projection read lowering.

use crate::abi::{self, RuntimeSymbol};
use crate::lower::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirOperand, MirProjection,
    MirType, NumericWidth, Primitive, Rep, Type, Value, dense_vector_lanes,
    packed_tensor_kind_code, rep_of, resolve, tensor_kind_code, trap_text, types,
};

impl FunctionLower<'_, '_> {
    /// Checker-proven flat f64 access uses its current payload cell. Signed
    /// integer and bool accesses keep the generic path, whose check cost was
    /// lower on the list-heavy corpus workloads.
    pub(in crate::lower) fn direct_list_cell(
        &self,
        projection: &MirProjection,
        current_rep: Rep,
        ty: MirType,
    ) -> Option<&'static RuntimeSymbol> {
        if current_rep != Rep::List || !matches!(projection, MirProjection::ProvenIndex(_)) {
            return None;
        }
        let mut ty = ty.semantic_id();
        loop {
            match self.state.input.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Array(element) => {
                    return match resolve(self.state.input.types, *element) {
                        Type::Primitive(Primitive::Fractus)
                        | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64) => {
                            Some(&abi::LIST_F64_CELL)
                        }
                        _ => None,
                    };
                }
                _ => return None,
            }
        }
    }

    /// Read container/capture payload bits; unsupported projections decline.
    pub(in crate::lower) fn read_projection_bits(
        &mut self,
        projection: &MirProjection,
        current: Value,
        current_rep: Rep,
        ty: MirType,
    ) -> Lowered<Value> {
        let bits = match projection {
            MirProjection::ClosureCapture {
                environment,
                source,
            } => self.read_capture_projection(current, current_rep, *environment, *source)?,
            MirProjection::SharedCell => self.read_shared_cell_projection(current, current_rep)?,
            MirProjection::VectorLane(lane) => {
                self.read_vector_lane_projection(current, current_rep, *lane)?
            }
            MirProjection::ComplexPart(part) => {
                self.read_complex_part_projection(current, current_rep, *part)?
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index)
                if current_rep == Rep::Tensor =>
            {
                self.read_tensor_index_projection(current, ty, index)?
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index)
                if current_rep == Rep::Map =>
            {
                self.read_map_index_projection(current, ty, index)?
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                self.read_sequence_index_projection(projection, current, current_rep, ty, index)?
            }
            MirProjection::Field(name) => {
                self.read_field_projection(current, current_rep, ty, *name)?
            }
            MirProjection::VariantField { variant, field } => {
                self.read_variant_field_projection(current, current_rep, ty, *variant, *field)?
            }
            MirProjection::MatrixCell { row, column } => {
                let index = self.matrix_cell_index(ty, *row, *column)?;
                self.call_runtime(&abi::LIST_GET, &[current, index])?
            }
        };
        bits.ok_or_else(|| Decline::new("projection result"))
    }

    fn read_capture_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        environment: radix_mir::MirClosureEnvironmentId,
        source: radix_hir::DefId,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::Record {
            return Err(Decline::new("capture of a non-environment"));
        }
        let (position, _, _) = self.capture_slot(environment, source)?;
        let position = self.builder.ins().iconst(
            types::I64,
            i64::try_from(position).map_err(|_| Decline::new("capture index"))?,
        );
        self.call_runtime(&abi::RECORD_GET, &[current, position])
    }

    fn read_shared_cell_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::List {
            return Err(Decline::new("cell projection of a non-cell"));
        }
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.call_runtime(&abi::LIST_GET, &[current, zero])
    }

    fn read_vector_lane_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        lane: u8,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::List {
            return Err(Decline::new("lane of a non-vector"));
        }
        let lane = self.builder.ins().iconst(types::I64, i64::from(lane));
        self.call_runtime(&abi::LIST_GET, &[current, lane])
    }

    fn read_complex_part_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        part: radix_mir::MirComplexPart,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::Complex {
            return Err(Decline::new("complex part of a non-complex"));
        }
        let sym = match part {
            radix_mir::MirComplexPart::Real => &abi::COMPLEX_RE,
            radix_mir::MirComplexPart::Imag => &abi::COMPLEX_IM,
        };
        let value = self
            .call_runtime(sym, &[current])?
            .ok_or_else(|| Decline::new("complex part result"))?;
        Ok(Some(self.builder.ins().bitcast(
            types::I64,
            MemFlagsData::new(),
            value,
        )))
    }

    fn read_tensor_index_projection(
        &mut self,
        current: Value,
        ty: MirType,
        index: &MirOperand,
    ) -> Lowered<Option<Value>> {
        let Type::Tensor(element, _) = resolve(self.state.input.types, ty.semantic_id()) else {
            return Err(Decline::new("index of a non-tensor"));
        };
        let element = *element;
        // A vector element of dense scalar lanes reads as a fresh list of its lane cells,
        // the register-vector representation; any other element without a dense or
        // packed carrier has no host read.
        if tensor_kind_code(self.state.input.types, element).is_none()
            && dense_vector_lanes(self.state.input.types, element).is_none()
            && packed_tensor_kind_code(self.state.input.types, element).is_none()
        {
            return Err(crate::lower::decline_not_yet!(
                "tensor_index_element_representation",
                "tensor index element representation"
            ));
        }
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep != Rep::Int {
            return Err(Decline::new("tensor index representation"));
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        // A MIR index projection is a linear logical index, not a coordinate list.
        // Keep residency/view handling in the bridge without allocating a list per lane.
        let bits = self
            .call_runtime(&abi::device::TENSOR_INDEX, &[current, index])?
            .ok_or_else(|| Decline::new("tensor projection result"))?;
        let bits = if rep_of(self.state.input.types, MirType::semantic(element))? == Rep::Dec {
            self.decimal_operand(bits, Rep::Int, true)?
        } else {
            bits
        };
        Ok(Some(bits))
    }

    fn read_map_index_projection(
        &mut self,
        current: Value,
        ty: MirType,
        index: &MirOperand,
    ) -> Lowered<Option<Value>> {
        let (key_ty, value_ty) = self.map_types(ty)?;
        let (key, key_rep) = self.element_operand(index, key_ty)?;
        let tag = self.cell_tag_value(key_rep, key_ty)?;
        let key = self.element_bits(key, key_rep);
        // EDGE: an open-data map built by the host (a leaf reply record) keeps its values
        // raw-tagged, while native code stores each `value` as a box. The open read boxes
        // a raw entry and passes a boxed one through, so both read as the same `value`.
        if matches!(
            resolve(self.state.input.types, value_ty.semantic_id()),
            Type::Primitive(Primitive::Valor | Primitive::Json)
        ) {
            // A present key may hold none (a null box), so membership, not the read,
            // decides the missing-key trap.
            let present = self
                .call_runtime(&abi::MAP_HAS, &[current, tag, key])?
                .ok_or_else(|| Decline::new("open map membership result"))?;
            let zero = self.builder.ins().iconst(types::I8, 0);
            let missing = self.builder.ins().icmp(IntCC::Equal, present, zero);
            self.trap_if(missing, trap_text::MAP_MISSING_KEY)?;
            return self.call_runtime(&abi::MAP_GET_OPEN, &[current, tag, key]);
        }
        self.call_runtime(&abi::MAP_GET, &[current, tag, key])
    }

    fn read_sequence_index_projection(
        &mut self,
        projection: &MirProjection,
        current: Value,
        current_rep: Rep,
        ty: MirType,
        index: &MirOperand,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::List && current_rep != Rep::Tuple {
            return Err(Decline::new("index of a non-list"));
        }
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep == Rep::Tuple {
            return self.call_runtime(&abi::LIST_RANGE, &[current, index_val]);
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        if let Some(cell_abi) = self.direct_list_cell(projection, current_rep, ty) {
            let cell = self
                .call_runtime(cell_abi, &[current, index])?
                .ok_or_else(|| Decline::new("typed list cell result"))?;
            return Ok(Some(self.builder.ins().load(
                types::I64,
                MemFlagsData::new(),
                cell,
                0,
            )));
        }
        self.call_runtime(&abi::LIST_GET, &[current, index])
    }

    fn read_field_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        ty: MirType,
        name: radix_lexer::Symbol,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::Record {
            return Err(Decline::new("field of a non-genus"));
        }
        let (position, _) = self.field_slot(ty, name)?;
        let position = self.builder.ins().iconst(
            types::I64,
            i64::try_from(position).map_err(|_| Decline::new("field index"))?,
        );
        self.call_runtime(&abi::RECORD_GET, &[current, position])
    }

    fn read_variant_field_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        ty: MirType,
        variant: radix_types::DefId,
        field: radix_lexer::Symbol,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::Record {
            return Err(Decline::new("variant field of a non-enum"));
        }
        let (position, _) = self.variant_slot_for_type(ty, variant, field)?;
        let position = self.builder.ins().iconst(
            types::I64,
            i64::try_from(position).map_err(|_| Decline::new("field index"))?,
        );
        self.call_runtime(&abi::RECORD_GET, &[current, position])
    }
}
