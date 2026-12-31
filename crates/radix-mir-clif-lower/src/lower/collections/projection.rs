//! Container, record, complex, and tensor projection read lowering.

use std::mem::{offset_of, size_of};

use radix_runtime_contract::clif_shapes::{
    FaberClifListCell, FaberClifListHeader, FaberClifPackedByteListHeader, FaberClifRecordField,
    FaberClifRecordHeader,
};

use crate::abi;
use crate::lower::{
    BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirOperand,
    MirProjection, MirType, Primitive, Rep, Type, TypeId, Value, dense_kind_code,
    dense_vector_lanes, packed_tensor_kind_code, rep_of, resolve, tensor_kind_code, trap_text,
    types,
};

impl FunctionLower<'_, '_> {
    /// Whether `element` is a statically known, non-dynamic, non-wide layout stored directly in
    /// one [`FaberClifListCell`] payload slot. Dynamic/sum carriers (`Option`, `Union`, `value`,
    /// `json`, `unknown`) and wide values (`wide_storage`-backed) stay on the checked path.
    fn has_known_inline_list_element(&self, element: TypeId) -> bool {
        let Ok(rep) = rep_of(self.state.input.types, MirType::semantic(element)) else {
            return false;
        };
        !matches!(rep, Rep::Opt | Rep::ByteRef | Rep::ByteView)
            && !crate::lower::wide_limbs::is_wide_rep(rep)
    }

    /// Whether a MIR-proven packed byte-list projection can elide bounds checks and runtime calls.
    pub(in crate::lower) fn has_proven_inline_packed_byte_list_layout(
        &self,
        projection: &MirProjection,
        current_rep: Rep,
    ) -> bool {
        current_rep == Rep::PackedBytes
            && projection.is_proven_index()
            && self.packed_byte_list_displacements().is_some()
    }

    /// Byte displacements inside [`FaberClifPackedByteListHeader`] on 64-bit hosts.
    pub(in crate::lower) fn packed_byte_list_displacements(&self) -> Option<(i32, i32, i32)> {
        if self.state.pointer != types::I64 || size_of::<usize>() != 8 {
            return None;
        }
        Some((
            i32::try_from(offset_of!(FaberClifPackedByteListHeader, items)).ok()?,
            i32::try_from(offset_of!(FaberClifPackedByteListHeader, len)).ok()?,
            i32::try_from(offset_of!(FaberClifPackedByteListHeader, capacity)).ok()?,
        ))
    }

    /// Whether a MIR-proven list projection has a statically known flat [`FaberClifListHeader`]
    /// layout on a 64-bit host so bounds checks and runtime fallback calls can be elided.
    pub(in crate::lower) fn has_proven_inline_list_layout(
        &self,
        projection: &MirProjection,
        current_rep: Rep,
        ty: MirType,
    ) -> bool {
        if current_rep != Rep::List
            || !projection.is_proven_index()
            || self.list_slot_displacements().is_none()
        {
            return false;
        }
        let mut ty = ty.semantic_id();
        loop {
            match self.state.input.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Array(element)
                | Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. }
                | Type::Vector(element, _) => {
                    return self.has_known_inline_list_element(*element);
                }
                Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => return true,
                _ => return false,
            }
        }
    }

    /// Whether a MIR-proven tensor projection addresses one of the eight native dense scalar
    /// backing kinds (`f32`, `f64`, `i32`, `i64`, `u8`, `u32`, `u64`, `bool`). Decimal, complex,
    /// packed, lane-vector, optional, record, text, narrow-float, and sparse tensors stay on the
    /// checked path.
    pub(in crate::lower) fn has_proven_dense_tensor_layout(
        &self,
        projection: &MirProjection,
        ty: MirType,
    ) -> bool {
        if !projection.is_proven_index() {
            return false;
        }
        let mut id = ty.semantic_id();
        let element = loop {
            match self.state.input.types.get(id) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => id = *inner,
                Type::Tensor(element, _) => break *element,
                _ => return false,
            }
        };
        dense_kind_code(self.state.input.types, element).is_some()
            && rep_of(self.state.input.types, MirType::semantic(element))
                .is_ok_and(|rep| rep != Rep::Dec)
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
                self.read_tensor_index_projection(projection, current, ty, index)?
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
                if current_rep != Rep::Matrix {
                    return Err(Decline::new("matrix cell projection of non-matrix"));
                }
                let index = self.matrix_cell_index(ty, *row, *column)?;
                let cells_ptr = self.matrix_cells_ptr(current);
                let addr = self.matrix_cell_addr(cells_ptr, index);
                let payload = self.builder.ins().load(
                    types::I64,
                    cranelift_codegen::ir::MachMemFlags::new(),
                    addr,
                    0,
                );
                Some(payload)
            }
        };
        bits.ok_or_else(|| Decline::new("projection result"))
    }

    fn read_capture_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        environment: radix_mir_core::MirClosureEnvironmentId,
        source: radix_hir::DefId,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::Record {
            return Err(Decline::new("capture of a non-environment"));
        }
        let (position, _, _) = self.capture_slot(environment, source)?;
        self.inline_record_get(current, position).map(Some)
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
        self.inline_list_get(current, zero).map(Some)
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
        self.inline_list_get(current, lane).map(Some)
    }

    fn read_complex_part_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        part: radix_mir_core::MirComplexPart,
    ) -> Lowered<Option<Value>> {
        if current_rep != Rep::Complex {
            return Err(Decline::new("complex part of a non-complex"));
        }
        let sym = match part {
            radix_mir_core::MirComplexPart::Real => &abi::COMPLEX_RE,
            radix_mir_core::MirComplexPart::Imag => &abi::COMPLEX_IM,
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
        projection: &MirProjection,
        current: Value,
        ty: MirType,
        index: &MirOperand,
    ) -> Lowered<Option<Value>> {
        let Type::Tensor(element, _) = resolve(self.state.input.types, ty.semantic_id()) else {
            return Err(Decline::new("index of a non-tensor"));
        };
        let element = *element;
        if matches!(resolve(self.state.input.types, element), Type::Complex(_))
            && self
                .state
                .input
                .types
                .complex_float_format(element)
                .is_none()
        {
            return Err(crate::lower::decline_not_yet!(
                "complex_tensor_read",
                "complex tensor element read"
            ));
        }
        // A vector element of dense scalar lanes reads as a fresh list of its lane cells,
        // the register-vector representation; any other element without a dense or
        // packed carrier has no host read.
        if tensor_kind_code(self.state.input.types, element).is_none()
            && self
                .state
                .input
                .types
                .complex_float_format(element)
                .is_none()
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
        let symbol = if self.has_proven_dense_tensor_layout(projection, ty) {
            &abi::device::TENSOR_INDEX_UNCHECKED
        } else {
            &abi::device::TENSOR_INDEX
        };
        let bits = self
            .call_runtime(symbol, &[current, index])?
            .ok_or_else(|| Decline::new("tensor projection result"))?;
        let bits = if rep_of(self.state.input.types, MirType::semantic(element))? == Rep::Dec {
            self.decimal_cell_from_raw(bits, element)?
        } else if rep_of(self.state.input.types, MirType::semantic(element))? == Rep::Complex {
            self.complex_tensor_read_format(bits, element)?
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
        let key = self.element_bits_unpinned(key, key_rep)?;
        // EDGE: an open-data map built by the host (a leaf reply record) keeps its values
        // raw-tagged, while native code stores each `value` as a box. The open read boxes
        // a raw entry and passes a boxed one through, so both read as the same `value`.
        if matches!(
            resolve(self.state.input.types, value_ty.semantic_id()),
            Type::Primitive(Primitive::Value | Primitive::Json)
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
        if current_rep == Rep::PackedBytes {
            let (index_val, index_rep) = self.scalar(index)?;
            if index_rep == Rep::Tuple {
                return self.call_runtime(&abi::PACKED_BYTE_LIST_RANGE, &[current, index_val]);
            }
            let index = self.integer_index_for_operand(index, index_val, index_rep)?;
            if self.has_proven_inline_packed_byte_list_layout(projection, current_rep) {
                return self
                    .inline_packed_byte_list_get_unchecked(current, index)
                    .map(Some);
            }
            return self.inline_packed_byte_list_get(current, index).map(Some);
        }
        if current_rep != Rep::List && current_rep != Rep::Tuple {
            return Err(Decline::new("index of a non-list"));
        }
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep == Rep::Tuple {
            return self.call_runtime(&abi::LIST_RANGE, &[current, index_val]);
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        if self.has_proven_inline_list_layout(projection, current_rep, ty) {
            return self.inline_list_get_unchecked(current, index).map(Some);
        }
        self.inline_list_get(current, index).map(Some)
    }

    fn read_field_projection(
        &mut self,
        current: Value,
        current_rep: Rep,
        ty: MirType,
        name: radix_lexer::Symbol,
    ) -> Lowered<Option<Value>> {
        if self.message_projection(ty, name) {
            if current_rep == Rep::Text {
                return Ok(Some(current));
            }
            if current_rep == Rep::Opt {
                let text_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
                let is_text = self
                    .call_runtime(&abi::UNION_HAS_TAG, &[current, text_tag])?
                    .ok_or_else(|| Decline::new("fault union tag"))?;
                let record_tag = self.builder.ins().iconst(types::I32, abi::TAG_STRUCT);
                let is_record = self
                    .call_runtime(&abi::UNION_HAS_TAG, &[current, record_tag])?
                    .ok_or_else(|| Decline::new("fault union tag"))?;
                let valid = self.builder.ins().bor(is_text, is_record);
                let invalid = self.builder.ins().icmp_imm_s(IntCC::Equal, valid, 0);
                self.trap_if(invalid, "unknown fault carrier")?;
                let payload = self
                    .call_runtime(&abi::OPT_BITS, &[current])?
                    .ok_or_else(|| Decline::new("fault union payload"))?;
                let text_block = self.builder.create_block();
                let fault_block = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                self.builder
                    .ins()
                    .brif(is_text, text_block, &[], fault_block, &[]);
                self.builder.switch_to_block(text_block);
                self.builder.ins().jump(done, &[BlockArg::Value(payload)]);
                self.builder.switch_to_block(fault_block);
                let text = self
                    .call_runtime(&abi::FAULT_RECORD_MESSAGE, &[payload])?
                    .ok_or_else(|| Decline::new("fault message result"))?;
                let missing = self.builder.ins().icmp_imm_s(IntCC::Equal, text, 0);
                self.trap_if(missing, "unknown fault carrier")?;
                self.builder.ins().jump(done, &[BlockArg::Value(text)]);
                self.builder.switch_to_block(done);
                return Ok(Some(self.builder.block_params(done)[0]));
            }
            if current_rep == Rep::Record {
                let text = self
                    .call_runtime(&abi::FAULT_RECORD_MESSAGE, &[current])?
                    .ok_or_else(|| Decline::new("fault message result"))?;
                let missing = self.builder.ins().icmp_imm_s(IntCC::Equal, text, 0);
                self.trap_if(missing, "unknown fault carrier")?;
                return Ok(Some(text));
            }
            return Err(Decline::new("fault message carrier"));
        }
        if current_rep == Rep::Tuple
            && let Type::Point(space_ref) = resolve(self.state.input.types, ty.semantic_id())
        {
            let axes = self
                .state
                .input
                .types
                .space_ref_axes(space_ref)
                .ok_or_else(|| Decline::new("point space domain"))?;
            let order = axes
                .iter()
                .position(|(axis_name, _)| *axis_name == name)
                .ok_or_else(|| Decline::new("point unknown axis"))?;
            for &(_, axis_ty) in &axes {
                let rep = rep_of(self.state.input.types, MirType::semantic(axis_ty))?;
                if crate::lower::wide_limbs::is_wide_rep(rep) {
                    return Err(crate::lower::decline_not_yet!(
                        "point_wide_axis",
                        "point with wide axis"
                    ));
                }
            }
            let index = self.builder.ins().iconst(types::I64, order as i64);
            return self.inline_list_get_unchecked(current, index).map(Some);
        }
        if current_rep != Rep::Record {
            return Err(Decline::new("field of a non-genus"));
        }
        let (position, _) = self.field_slot(ty, name)?;
        self.inline_record_get(current, position).map(Some)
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
        self.inline_record_get(current, position).map(Some)
    }

    /// Byte displacements inside [`FaberClifRecordHeader`] and [`FaberClifRecordField`]
    /// for slot `position`, or `None` when the displacement exceeds `i32` or the host
    /// pointer width is not 64-bit.
    fn record_slot_displacements(&self, position: usize) -> Option<(i32, i32, i32, i32, i32)> {
        if self.state.pointer != types::I64 || size_of::<usize>() != 8 {
            return None;
        }
        let base = position.checked_mul(size_of::<FaberClifRecordField>())?;
        let fields_disp = i32::try_from(offset_of!(FaberClifRecordHeader, fields)).ok()?;
        let len_disp = i32::try_from(offset_of!(FaberClifRecordHeader, len)).ok()?;
        let tag_disp =
            i32::try_from(base.checked_add(offset_of!(FaberClifRecordField, tag))?).ok()?;
        let init_disp =
            i32::try_from(base.checked_add(offset_of!(FaberClifRecordField, initialized))?).ok()?;
        let bits_disp =
            i32::try_from(base.checked_add(offset_of!(FaberClifRecordField, bits))?).ok()?;
        Some((fields_disp, len_disp, tag_disp, init_disp, bits_disp))
    }

    /// Load field `position`'s bits inline from a runtime `Record` header, returning `0`
    /// on the cold out-of-bounds path (matching `__faber_clif_v1_record_get`).
    pub(in crate::lower) fn inline_record_get(
        &mut self,
        record: Value,
        position: usize,
    ) -> Lowered<Value> {
        let pos_i64 = i64::try_from(position).map_err(|_| Decline::new("field index"))?;
        let Some((fields_disp, len_disp, _, _, bits_disp)) =
            self.record_slot_displacements(position)
        else {
            let pos = self.builder.ins().iconst(types::I64, pos_i64);
            return self
                .call_runtime(&abi::RECORD_GET, &[record, pos])?
                .ok_or_else(|| Decline::new("record get result"));
        };
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), record, len_disp);
        let in_bounds = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, len, pos_i64);

        let hit = self.builder.create_block();
        let miss = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(miss);
        self.builder.append_block_param(done, types::I64);
        self.builder.ins().brif(in_bounds, hit, &[], miss, &[]);

        self.builder.switch_to_block(hit);
        let fields = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), record, fields_disp);
        let bits = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), fields, bits_disp);
        self.builder.ins().jump(done, &[BlockArg::Value(bits)]);

        self.builder.switch_to_block(miss);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().jump(done, &[BlockArg::Value(zero)]);

        self.builder.switch_to_block(done);
        Ok(self.builder.block_params(done)[0])
    }

    /// Byte displacements inside [`FaberClifListHeader`] and [`FaberClifListCell`]:
    /// the items pointer, the length, the cell stride shift and the payload offset.
    /// `None` when the host pointer width is not 64-bit or the stride is not a power
    /// of two, in which case the caller keeps the runtime helper.
    fn list_slot_displacements(&self) -> Option<(i32, i32, u32, i32, i32)> {
        if self.state.pointer != types::I64 || size_of::<usize>() != 8 {
            return None;
        }
        let stride = size_of::<FaberClifListCell>();
        if !stride.is_power_of_two() {
            return None;
        }
        Some((
            i32::try_from(offset_of!(FaberClifListHeader, items)).ok()?,
            i32::try_from(offset_of!(FaberClifListHeader, len)).ok()?,
            stride.trailing_zeros(),
            i32::try_from(offset_of!(FaberClifListCell, tag)).ok()?,
            i32::try_from(offset_of!(FaberClifListCell, bits)).ok()?,
        ))
    }

    /// Address of cell `index` in the list's contiguous cell buffer.
    fn list_cell_address(
        &mut self,
        list: Value,
        index: Value,
        items_disp: i32,
        stride_shift: u32,
    ) -> Value {
        let items = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, items_disp);
        let offset = self
            .builder
            .ins()
            .ishl_imm_u(index, i64::from(stride_shift));
        self.builder.ins().iadd(items, offset)
    }

    /// Load element `index`'s bits inline from a runtime `List`, branching to
    /// `__faber_clif_v1_list_get` for the cold out-of-bounds trap. The unsigned
    /// compare against the length rejects both negative and past-the-end indices,
    /// exactly as `usize::try_from(index)` plus `get` does in the runtime helper.
    pub(in crate::lower) fn inline_list_get(
        &mut self,
        list: Value,
        index: Value,
    ) -> Lowered<Value> {
        let Some((items_disp, len_disp, stride_shift, _, bits_disp)) =
            self.list_slot_displacements()
        else {
            return self
                .call_runtime(&abi::LIST_GET, &[list, index])?
                .ok_or_else(|| Decline::new("list get result"));
        };
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, len_disp);
        let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, index, len);

        let hit = self.builder.create_block();
        let miss = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(miss);
        self.builder.append_block_param(done, types::I64);
        self.builder.ins().brif(in_bounds, hit, &[], miss, &[]);

        self.builder.switch_to_block(hit);
        let cell = self.list_cell_address(list, index, items_disp, stride_shift);
        let bits = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), cell, bits_disp);
        self.builder.ins().jump(done, &[BlockArg::Value(bits)]);

        self.builder.switch_to_block(miss);
        let bits = self
            .call_runtime(&abi::LIST_GET, &[list, index])?
            .ok_or_else(|| Decline::new("list get result"))?;
        self.builder.ins().jump(done, &[BlockArg::Value(bits)]);

        self.builder.switch_to_block(done);
        Ok(self.builder.block_params(done)[0])
    }

    /// Load element `index`'s bits directly from a runtime `List` whose index was proved
    /// in bounds by MIR, omitting the length load, bounds comparison, and runtime fallback.
    pub(in crate::lower) fn inline_list_get_unchecked(
        &mut self,
        list: Value,
        index: Value,
    ) -> Lowered<Value> {
        let Some((items_disp, _, stride_shift, _, bits_disp)) = self.list_slot_displacements()
        else {
            return self
                .call_runtime(&abi::LIST_GET, &[list, index])?
                .ok_or_else(|| Decline::new("list get result"));
        };
        let cell = self.list_cell_address(list, index, items_disp, stride_shift);
        Ok(self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), cell, bits_disp))
    }

    /// Store `(tag, bits)` directly into element `index` of a runtime `List` whose index was
    /// proved in bounds by MIR, omitting the length load, bounds comparison, and runtime fallback.
    pub(in crate::lower) fn inline_list_set_unchecked(
        &mut self,
        list: Value,
        index: Value,
        tag: Value,
        bits: Value,
    ) -> Lowered<()> {
        let Some((items_disp, _, stride_shift, tag_disp, bits_disp)) =
            self.list_slot_displacements()
        else {
            self.call_runtime(&abi::LIST_SET, &[list, index, tag, bits])?;
            return Ok(());
        };
        let cell = self.list_cell_address(list, index, items_disp, stride_shift);
        self.builder
            .ins()
            .store(MemFlagsData::new(), tag, cell, tag_disp);
        self.builder
            .ins()
            .store(MemFlagsData::new(), bits, cell, bits_disp);
        Ok(())
    }

    /// Store `(tag, bits)` into element `index` inline, branching to
    /// `__faber_clif_v1_list_set` for the cold out-of-bounds trap.
    pub(in crate::lower) fn inline_list_set(
        &mut self,
        list: Value,
        index: Value,
        tag: Value,
        bits: Value,
    ) -> Lowered<()> {
        let Some((items_disp, len_disp, stride_shift, tag_disp, bits_disp)) =
            self.list_slot_displacements()
        else {
            self.call_runtime(&abi::LIST_SET, &[list, index, tag, bits])?;
            return Ok(());
        };
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, len_disp);
        let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, index, len);

        let hit = self.builder.create_block();
        let miss = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(miss);
        self.builder.ins().brif(in_bounds, hit, &[], miss, &[]);

        self.builder.switch_to_block(hit);
        let cell = self.list_cell_address(list, index, items_disp, stride_shift);
        self.builder
            .ins()
            .store(MemFlagsData::new(), tag, cell, tag_disp);
        self.builder
            .ins()
            .store(MemFlagsData::new(), bits, cell, bits_disp);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(miss);
        self.call_runtime(&abi::LIST_SET, &[list, index, tag, bits])?;
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        Ok(())
    }

    /// Store `(tag, bits)` inline into an already-initialized `Record` field slot,
    /// falling back to `__faber_clif_v1_record_set` on the cold growth/first-write path.
    pub(in crate::lower) fn inline_record_set(
        &mut self,
        record: Value,
        position: usize,
        field_name: &str,
        tag: Value,
        bits: Value,
    ) -> Lowered<()> {
        let pos_i64 = i64::try_from(position).map_err(|_| Decline::new("field index"))?;
        let Some((fields_disp, len_disp, tag_disp, init_disp, bits_disp)) =
            self.record_slot_displacements(position)
        else {
            let pos = self.builder.ins().iconst(types::I64, pos_i64);
            let field = self.text_literal(field_name.as_bytes())?;
            self.call_runtime(&abi::RECORD_SET, &[record, pos, field, tag, bits])?;
            return Ok(());
        };
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), record, len_disp);
        let in_bounds = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, len, pos_i64);

        let check_init = self.builder.create_block();
        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder
            .ins()
            .brif(in_bounds, check_init, &[], slow, &[]);

        self.builder.switch_to_block(check_init);
        let fields = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), record, fields_disp);
        let initialized =
            self.builder
                .ins()
                .load(types::I32, MemFlagsData::new(), fields, init_disp);
        let is_init = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::NotEqual, initialized, 0);
        self.builder.ins().brif(is_init, fast, &[], slow, &[]);

        self.builder.switch_to_block(fast);
        self.builder
            .ins()
            .store(MemFlagsData::new(), tag, fields, tag_disp);
        self.builder
            .ins()
            .store(MemFlagsData::new(), bits, fields, bits_disp);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(slow);
        let pos = self.builder.ins().iconst(types::I64, pos_i64);
        let field = self.text_literal(field_name.as_bytes())?;
        self.call_runtime(&abi::RECORD_SET, &[record, pos, field, tag, bits])?;
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        Ok(())
    }
}
