//! Tensor cell encoding, collection operations, views, creation, and shape bridge lowering.

use crate::abi;
use crate::lower::conversion_payload::label;
use crate::lower::{
    BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCollectionOp, MirOperand,
    MirPlace, MirRuntimeCall, MirShapeCheck, MirType, Module, NumericWidth, Primitive, Rep, Type,
    TypeId, TypeTable, Value, convert, dense_vector_lanes, optional_tensor_kind_code,
    packed_tensor_kind_code, record_tensor_kind_code, rep_of, resolve, tensor_kind_code, trap_text,
    types,
};
use handroll::FxHashSet;
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirIntrinsic,
    MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTempId,
};

fn coordinate_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => Some(temp),
            _ => None,
        },
        _ => None,
    }
}

impl FunctionLower<'_, '_> {
    /// Lower `tensor.max([identity])` and `tensor.min([identity])`.
    pub(super) fn collection_tensor_extremum(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        if !(1..=2).contains(&args.len()) {
            return Err(Decline::new("tensor extremum arity"));
        }
        let identity = if let Some(identity) = args.get(1) {
            let float = MirType::semantic(self.state.input.types.primitive(Primitive::Float));
            let (value, rep) = self.element_operand(identity, float)?;
            self.wrap_some(value, rep)?
        } else {
            self.builder.ins().iconst(types::I64, 0)
        };
        let maximum = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(op == MirCollectionOp::TensorMax));
        let result = self
            .call_runtime(&abi::device::TENSOR_EXTREMUM, &[handle, maximum, identity])?
            .ok_or_else(|| Decline::new("tensor extremum result"))?;
        let Some(destination) = destination else {
            return Ok(());
        };
        let (_, rep) = self.place_slot(destination)?;
        let destination_ty = self.place_type(destination)?;
        let payload_ty = match resolve(self.state.input.types, destination_ty.semantic_id()) {
            Type::Option(inner) => MirType::semantic(*inner),
            _ => destination_ty,
        };
        // The bridge always returns a binary64 box; do not reinterpret it as
        // integer bits even when the source tensor has integer elements.
        if rep_of(self.state.input.types, payload_ty)? != Rep::Float {
            return Err(crate::lower::decline_not_yet!(
                "non_floating_tensor_extremum_result",
                "non-floating tensor extremum result"
            ));
        }
        let result = self.coerce(result, Rep::Opt, rep)?;
        let result = if rep == Rep::Float {
            self.round_float_cell(result, self.place_type(destination)?)?
        } else {
            result
        };
        self.define_result(destination, Some(result), rep)
    }

    /// Lower `tensor.sum()` through the dense bridge, declining `d64` by name.
    pub(super) fn collection_tensor_sum(
        &mut self,
        destination: Option<&MirPlace>,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let element = self.tensor_element_type(receiver)?;
        let element_ty = MirType::semantic(element);
        let rep = rep_of(self.state.input.types, element_ty)?;
        // A decimal sum runs exact past the i64 carrier on the interpreter;
        // the bridge's i64 sum would wrap, so it stays declined by name.
        if Self::element_is_decimal(self.state.input.types, element) {
            return Err(crate::lower::decline_not_yet!(
                "decimal_tensor_sum",
                "decimal tensor sum"
            ));
        }
        let kind = if let Some(format) = self.state.input.types.complex_float_format(element) {
            abi::device::complex_sum_kind_code(format)
        } else {
            tensor_kind_code(self.state.input.types, element).ok_or_else(|| {
                crate::lower::decline_not_yet!("tensor_sum_element", "tensor sum element")
            })?
        };
        // A complex cell is one boxed runner value; the bridge sums its two components as
        // binary64 and re-rounds the pair to the declared component format.
        let kind = self.builder.ins().iconst(types::I64, kind);
        let bits = self
            .call_runtime(&abi::device::TENSOR_SUM, &[handle, kind])?
            .ok_or_else(|| Decline::new("tensor sum result"))?;
        if rep == Rep::Complex {
            return self.finish_collection(destination, (Some(bits), Rep::Complex));
        }
        let value = self.element_value(bits, rep);
        self.finish_collection(destination, (Some(value), rep))
    }

    /// The bridge storage code a flat list and a tensor of `element` exchange cells under, or a named
    /// decline. A `u64` element can exceed the integer cell, so it stays declined, and a `d64`
    /// element stays declined because the flat-list exchange moves decimal handles while the
    /// tensor moves raw carriers.
    pub(super) fn flat_kind(&self, element: TypeId, what: &'static str) -> Lowered<i64> {
        if Self::element_is_decimal(self.state.input.types, element) {
            return Err(crate::lower::decline_not_yet!(
                "decimal_element",
                format!("decimal {what} element")
            ));
        }
        match tensor_kind_code(self.state.input.types, element)
            .or_else(|| packed_tensor_kind_code(self.state.input.types, element))
        {
            Some(kind) => Ok(kind),
            None => Err(crate::lower::decline_not_yet!(
                "element",
                format!("{what} element")
            )),
        }
    }

    /// The bridge kind a flat list's cells fill a tensor under. An optional element
    /// (`T ∪ none` over a dense inner carrier) crosses as boxed cells under the
    /// optional kind — each list cell is an optional cell the bridge decodes to its
    /// inner carrier or the none value — while every other element keeps the dense
    /// kind `flat_kind` admits.
    pub(in crate::lower) fn tensor_from_flat_kind(&self, element: TypeId) -> Lowered<i64> {
        match optional_tensor_kind_code(self.state.input.types, element) {
            Some(kind) => Ok(kind),
            None if self
                .state
                .input
                .types
                .complex_float_format(element)
                .is_some() =>
            {
                Ok(tensor_kind_code(self.state.input.types, element)
                    .unwrap_or(abi::device::TENSOR_KIND_CF64))
            }
            None => self.flat_kind(element, "tensor from flat"),
        }
    }

    /// Whether a tensor element is a decimal (`d64`, bare `decimal`, or `decimal[W, S]`).
    pub(super) fn element_is_decimal(table: &TypeTable, element: TypeId) -> bool {
        matches!(resolve(table, element), Type::Primitive(Primitive::Decimal))
            || matches!(
                resolve(table, element),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
            )
    }

    /// Whether a tensor element is a non-`d64` parameterized decimal (`decimal[W, S]`).
    fn element_is_param_decimal(table: &TypeTable, element: TypeId) -> bool {
        matches!(
            resolve(table, element),
            Type::SizedNumeric(Primitive::Int, NumericWidth::DecimalBits(_))
        )
    }

    /// The raw cell carrier of a decimal tensor cell: the store policy
    /// (half-even at the declared `(W, S)`, trapped outside the `W`-bit carrier) applied before
    /// the bits cross to the bridge, whose decimal cells are raw `TAG_INT`
    /// carriers. The suffix names the cell store in the trap text.
    pub(in crate::lower) fn decimal_cell_raw(
        &mut self,
        value: Value,
        element_id: TypeId,
        what: &str,
    ) -> Lowered<Value> {
        let dec_width = match resolve(self.state.input.types, element_id) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => *width,
            _ => NumericWidth::D64,
        };
        let suffix = trap_text::d64_store_suffix(what);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        match dec_width {
            NumericWidth::DecimalBits(fmt) => {
                let bits = self.builder.ins().iconst(types::I32, i64::from(fmt.bits()));
                let scale = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(fmt.scale()));
                self.call_runtime(&abi::DEC_CELL_WS, &[value, bits, scale, pointer, length])?
                    .ok_or_else(|| Decline::new("decimal tensor cell result"))
            }
            _ => self
                .call_runtime(&abi::DEC_CELL, &[value, pointer, length])?
                .ok_or_else(|| Decline::new("decimal tensor cell result")),
        }
    }

    /// Rebuild a decimal runtime handle from a raw stored tensor cell carrier, preserving
    /// the element's declared scale (`S` for `decimal[W, S]`, `8` for `d64` / bare `decimal`).
    pub(in crate::lower) fn decimal_cell_from_raw(
        &mut self,
        bits: Value,
        element_id: TypeId,
    ) -> Lowered<Value> {
        let dec_width = match resolve(self.state.input.types, element_id) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => *width,
            _ => NumericWidth::D64,
        };
        match dec_width {
            NumericWidth::DecimalBits(fmt) => {
                let scale = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(fmt.scale()));
                self.call_runtime(&abi::DEC_STORED_SCALED, &[bits, scale])?
                    .ok_or_else(|| Decline::new("decimal tensor cell decode result"))
            }
            _ => self.decimal_operand(bits, Rep::Int, true),
        }
    }

    /// The (tag, bits) cells a tensor element of `element` crosses the bridge under.
    /// Decimal cells carry their raw stored carrier under `TAG_INT`; every other
    /// admitted element keeps its own tag and payload bits.
    fn tensor_cell(
        &mut self,
        value: Value,
        rep: Rep,
        element: MirType,
        element_id: TypeId,
        what: &str,
    ) -> Lowered<(Value, Value)> {
        if Self::element_is_decimal(self.state.input.types, element_id) {
            let raw = self.decimal_cell_raw(value, element_id, what)?;
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
            return Ok((tag, raw));
        }
        let tag = self.cell_tag_value(rep, element)?;
        let bits = self.element_bits(value, rep)?;
        Ok((tag, bits))
    }

    /// Copy the cells of a tensor operand into a fresh list of `element`, defining `destination`.
    pub(in crate::lower) fn tensor_to_list(
        &mut self,
        destination: &MirPlace,
        tensor: &MirOperand,
        element: TypeId,
    ) -> Lowered<()> {
        let (handle, handle_rep) = self.scalar(tensor)?;
        if handle_rep != Rep::Tensor {
            return Err(Decline::new("tensor flatten receiver"));
        }
        // A vector element of dense scalar lanes flattens into a list of lane lists: the
        // bridge reads each boxed vector and emits one `TAG_LIST` cell per element.
        // Packed and complex elements keep the scalar route.
        if tensor_kind_code(self.state.input.types, element).is_none()
            && packed_tensor_kind_code(self.state.input.types, element).is_none()
            && self
                .state
                .input
                .types
                .complex_float_format(element)
                .is_none()
        {
            dense_vector_lanes(self.state.input.types, element).ok_or_else(|| {
                crate::lower::decline_not_yet!("tensor_flatten_element", "tensor flatten element")
            })?;
            let list_tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
            let list = self
                .call_runtime(&abi::device::TENSOR_FLATTEN, &[handle, list_tag])?
                .ok_or_else(|| Decline::new("tensor flatten result"))?;
            return self.define_result(destination, Some(list), Rep::List);
        }
        let list = self.element_tensor_list(handle, element)?;
        self.define_result(destination, Some(list), Rep::List)
    }

    /// Read dense scalar cells in logical row-major order, retaining each element's display
    /// tag (notably binary32 and bool). Unsupported cell exchanges decline before execution.
    pub(in crate::lower) fn dense_tensor_list(
        &mut self,
        handle: Value,
        element: TypeId,
    ) -> Lowered<Value> {
        // This list keeps its dense-only contract: a packed tensor's cells exchange
        // through the word-image, flat and flatten routes, not here.
        if packed_tensor_kind_code(self.state.input.types, element).is_some() {
            return Err(crate::lower::decline_not_yet!(
                "element",
                "tensor flatten element"
            ));
        }
        self.flat_kind(element, "tensor flatten")?;
        self.tensor_cell_list(handle, element)
    }

    /// Like [`Self::dense_tensor_list`], but a `d64` tensor's raw carriers come back as decimal
    /// handles, the elements of a `list<d64>`; used where the list is the element-typed
    /// flatten or its display.
    pub(in crate::lower) fn element_tensor_list(
        &mut self,
        handle: Value,
        element: TypeId,
    ) -> Lowered<Value> {
        if !Self::element_is_decimal(self.state.input.types, element)
            && self
                .state
                .input
                .types
                .complex_float_format(element)
                .is_none()
        {
            self.flat_kind(element, "tensor flatten")?;
        }
        self.tensor_cell_list(handle, element)
    }

    fn tensor_cell_list(&mut self, handle: Value, element: TypeId) -> Lowered<Value> {
        if Self::element_is_param_decimal(self.state.input.types, element) {
            return Err(crate::lower::decline_not_yet!(
                "param_decimal_tensor_flat",
                "parameterized decimal tensor flatten"
            ));
        }
        let element_ty = MirType::semantic(element);
        let rep = rep_of(self.state.input.types, element_ty)?;
        let tag = self.cell_tag_value(rep, element_ty)?;
        let list = self
            .call_runtime(&abi::device::TENSOR_FLATTEN, &[handle, tag])?
            .ok_or_else(|| Decline::new("tensor flatten result"))?;
        if let Some(format) = self.state.input.types.complex_float_format(element)
            && format != radix_types::FloatFormat::F64
        {
            let fmt = self
                .builder
                .ins()
                .iconst(types::I32, Self::pack_float_format(format));
            self.call_runtime(&abi::COMPLEX_LIST_REFORMAT, &[list, fmt])?
                .ok_or_else(|| Decline::new("complex tensor flatten format"))
        } else {
            Ok(list)
        }
    }

    /// The element type of a tensor-typed operand's storage, or a named decline.
    pub(in crate::lower) fn tensor_element_type(&self, operand: &MirOperand) -> Lowered<TypeId> {
        let ty = self.operand_type(operand)?;
        match self.state.input.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) | Type::Sparse(element, _) => Ok(*element),
            Type::Field {
                element,
                layout: radix_types::FieldLayout::Compact,
                ..
            } => radix_types::compact_field_carrier_type(self.state.input.types, *element)
                .ok_or_else(|| Decline::new("compact field backing carrier type")),
            Type::Field {
                element,
                layout: radix_types::FieldLayout::Masked,
                ..
            } if radix_types::compact_scalar_field_kind(self.state.input.types, *element)
                .is_some() =>
            {
                Ok(*element)
            }
            _ => Err(Decline::new("tensor operand type")),
        }
    }

    /// Lower the bridge-backed tensor collection operations: creation by fill and shape,
    /// checked coordinate reads and coordinate writes. The element carrier comes from the
    /// call's result type (creation) or the receiver's element type (reads/writes); the
    /// shape and index operands are runtime lists of integer cells the bridge validates
    /// with the interpreter's own failure behavior. Optional reads decline by name.
    pub(in crate::lower) fn tensor_collection(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        match op {
            MirCollectionOp::TensorTranspose => self.tensor_transpose(destination, args),
            MirCollectionOp::TensorSliceNd => self.tensor_view(destination, op, args),
            MirCollectionOp::TensorConcat => self.tensor_concat(destination, args),
            MirCollectionOp::TensorSliceAxis => self.tensor_slice_axis(destination, args),
            MirCollectionOp::TensorSlice => self.tensor_slice(destination, args),
            MirCollectionOp::TensorShift => self.tensor_shift(destination, args),
            MirCollectionOp::TensorCopyInto => self.tensor_copy_into(args),
            MirCollectionOp::TensorSliceView => self.tensor_slice_view_copy_into(args),
            MirCollectionOp::TensorMean => self.tensor_mean(destination, args),
            MirCollectionOp::TensorReshape | MirCollectionOp::TensorExpand => {
                self.tensor_reshape_or_expand(destination, op, args)
            }
            MirCollectionOp::TensorMaterialize => self.tensor_materialize(destination, args),
            MirCollectionOp::SparseDensify => self.tensor_sparse_densify(destination, args),
            MirCollectionOp::SparseNonzeroCount => {
                self.tensor_sparse_nonzero_count(destination, args)
            }
            MirCollectionOp::TensorRank => self.tensor_rank(destination, args),
            MirCollectionOp::TensorShape => self.tensor_shape(destination, args),
            MirCollectionOp::TensorCreate => self.tensor_create(destination, call, args),
            MirCollectionOp::TensorGet | MirCollectionOp::SparseGet => {
                self.tensor_get(destination, call, args)
            }
            MirCollectionOp::TensorSet | MirCollectionOp::SparseSet => self.tensor_set(op, args),
            MirCollectionOp::TensorFill => self.tensor_fill(destination, args),
            MirCollectionOp::TensorFlatten => self.tensor_flatten(destination, call, args),
            MirCollectionOp::TensorFromFlat => self.tensor_from_flat(destination, call, args),
            _ => Err(crate::lower::decline_not_yet!(
                "device_collection_operation",
                "device collection operation"
            )),
        }
    }

    fn lower_handle_array(&mut self, operands: &[MirOperand]) -> Lowered<(Value, Value)> {
        let mut values = Vec::with_capacity(operands.len());
        for operand in operands {
            let (handle, _) = self.word_operand(operand, false)?;
            values.push(handle);
        }
        self.lower_word_array(&values)
    }

    /// Select arrays constructed before their sole use in this block. Ordinary list temporaries
    /// and lists of coordinates with dynamic arity continue through the list ABI.
    pub(in crate::lower) fn fixed_tensor_coordinate_temps(
        &self,
        statements: &[MirStatement],
        uses: &crate::lower::fast_store::TempUses,
    ) -> FxHashSet<MirTempId> {
        let table = self.state.input.types;
        let mut constructed = FxHashSet::default();
        let mut coordinates = FxHashSet::default();
        for statement in statements {
            match &statement.kind {
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } if let MirPlaceBase::Temp(temp) = destination.base
                    && destination.projections.is_empty()
                    && uses.read_count(temp) == 1
                    && uses.write_count(temp) == 1
                    && aggregate.kind == MirAggregateKind::Array
                    && let MirAggregateFields::Ordered(items) = &aggregate.fields
                    && !items.is_empty()
                    && items.len() <= (i32::MAX as usize) / 8
                    && items
                        .iter()
                        .all(|item| matches!(item, MirAggregateItem::Operand(_)))
                    && let Ok(element) = self.element_type(aggregate.ty)
                    && rep_of(table, element).is_ok_and(|rep| rep == Rep::Int)
                    && Self::cell_tag(table, Rep::Int, element)
                        .is_ok_and(|tag| tag == abi::TAG_INT) =>
                {
                    constructed.insert(temp);
                }
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(
                            MirCollectionOp::TensorGet | MirCollectionOp::TensorSet
                        )
                    ) && !matches!(
                        resolve(table, call.return_ty.semantic_id()),
                        Type::Option(_)
                    ) && let [receiver, index, ..] = call.args.as_slice()
                        && let Some(temp) = coordinate_temp(index)
                        && constructed.contains(&temp)
                        && let Ok(receiver) = self.operand_type(receiver)
                        && let Some(element) = match resolve(table, receiver.semantic_id()) {
                            Type::Tensor(element, _) => Some(*element),
                            Type::Field {
                                element,
                                layout: radix_types::FieldLayout::Compact,
                                ..
                            } => radix_types::compact_field_carrier_type(table, *element),
                            Type::Field {
                                element,
                                layout: radix_types::FieldLayout::Masked,
                                ..
                            } if radix_types::compact_scalar_field_kind(table, *element)
                                .is_some() =>
                            {
                                Some(*element)
                            }
                            _ => None,
                        }
                        && crate::lower::dense_kind_code(table, element).is_some()
                        && rep_of(table, MirType::semantic(element))
                            .is_ok_and(|rep| rep != Rep::Dec) =>
                {
                    coordinates.insert(temp);
                }
                _ => {}
            }
        }
        coordinates
    }

    pub(in crate::lower) fn construct_tensor_coordinate_words(
        &mut self,
        temp: MirTempId,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("fixed tensor coordinate fields"));
        };
        let element = self.element_type(aggregate.ty)?;
        let mut words = Vec::with_capacity(items.len());
        for item in items {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(Decline::new("spread in fixed tensor coordinates"));
            };
            let (value, rep) = self.element_operand(operand, element)?;
            words.push(self.element_bits(value, rep)?);
        }
        // Snapshot here, before intervening statements can change any operand.
        self.tensor_coordinate_words.insert(temp, words);
        Ok(())
    }

    pub(in crate::lower) fn fixed_coordinate_words(&self, index: &MirOperand) -> Option<&[Value]> {
        self.tensor_coordinate_words
            .get(&coordinate_temp(index)?)
            .map(Vec::as_slice)
    }

    fn tensor_coordinate_array(&mut self, index: &MirOperand) -> Lowered<Option<(Value, Value)>> {
        let Some(words) = self.fixed_coordinate_words(index).map(<[Value]>::to_vec) else {
            return Ok(None);
        };
        self.lower_word_array(&words).map(Some)
    }

    /// Store `values` in order in one fresh explicit stack slot: (pointer, count).
    pub(in crate::lower) fn lower_word_array(
        &mut self,
        values: &[Value],
    ) -> Lowered<(Value, Value)> {
        let count = values.len();
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                (count * 8) as u32,
                3,
            ));
        let ptr_ty = self.state.module.target_config().pointer_type();
        let ptr = self.builder.ins().stack_addr(ptr_ty, slot, 0);
        for (index, value) in values.iter().enumerate() {
            self.builder.ins().store(
                cranelift_codegen::ir::MachMemFlags::trusted(),
                *value,
                ptr,
                (index * 8) as i32,
            );
        }
        let len = self.builder.ins().iconst(types::I64, count as i64);
        Ok((ptr, len))
    }

    /// A static axis permutation keeps storage identity: the map travels as a stack array of
    /// source axes, one per output axis, and the bridge takes it as a view or refuses it.
    pub(in crate::lower) fn tensor_permute(
        &mut self,
        destination: Option<&MirPlace>,
        axes: &[u8],
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [receiver] = args else {
            return Err(Decline::new("tensor permute arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor permute receiver")?;
        let element = self.tensor_element_type(receiver)?;
        if self.state.inline_call_depth
            && axes == [1, 0]
            && packed_tensor_kind_code(self.state.input.types, element)
                .and_then(abi::device::packed_kind_of)
                .is_some()
        {
            let view = self
                .call_runtime(&abi::device::PACKED_TENSOR_TRANSPOSE, &[handle])?
                .ok_or_else(|| Decline::new("tensor permute result"))?;
            return self.finish_collection(destination, (Some(view), Rep::Tensor));
        }
        if self.state.inline_call_depth {
            return Err(crate::lower::decline_not_yet!(
                "tensor_permute",
                "tensor permute requires the device bridge"
            ));
        }
        let axes: Vec<_> = axes
            .iter()
            .map(|&axis| self.builder.ins().iconst(types::I64, i64::from(axis)))
            .collect();
        let (axes_ptr, axis_count) = self.lower_word_array(&axes)?;
        let view = self
            .call_runtime(
                &abi::device::TENSOR_PERMUTE,
                &[handle, axes_ptr, axis_count],
            )?
            .ok_or_else(|| Decline::new("tensor permute result"))?;
        self.finish_collection(destination, (Some(view), Rep::Tensor))
    }

    fn tensor_concat(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        if args.len() < 3 {
            return Err(Decline::new("tensor concat arity"));
        }
        let (axis, _) = self.word_operand(&args[0], false)?;
        let (peers_ptr, peer_count) = self.lower_handle_array(&args[1..])?;
        let result =
            self.call_runtime(&abi::device::TENSOR_CONCAT, &[axis, peers_ptr, peer_count])?;
        // The bridge returns a fresh tensor handle; store it as Rep::Tensor, not as a bare
        // integer cell — otherwise define_result declines with a representation mismatch.
        self.finish_collection(destination, (result, Rep::Tensor))
    }

    fn tensor_slice_axis(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        if args.len() < 4 {
            return Err(Decline::new("tensor slice axis arity"));
        }
        let (axis, _) = self.word_operand(&args[0], false)?;
        let (index, _) = self.word_operand(&args[1], false)?;
        let (source, _) = self.word_operand(&args[2], false)?;
        let (witnesses_ptr, witness_count) = self.lower_handle_array(&args[3..])?;
        let result = self.call_runtime(
            &abi::device::TENSOR_SLICE_AXIS,
            &[axis, index, source, witnesses_ptr, witness_count],
        )?;
        self.finish_collection(destination, (result, Rep::Tensor))
    }

    /// Views retain storage identity and residency; only the descriptor gets a fresh handle.
    fn tensor_view(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (symbol, count) = match op {
            MirCollectionOp::TensorSliceNd => (&abi::device::TENSOR_SLICE_ND, 6),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_view_operation",
                    "tensor view operation"
                ));
            }
        };
        if args.len() != count {
            return Err(Decline::new("tensor view arity"));
        }
        let mut values = Vec::with_capacity(count);
        for (index, operand) in args.iter().enumerate() {
            let (value, rep) = self.scalar(operand)?;
            let expected = if index == 0 { Rep::Tensor } else { Rep::List };
            if rep != expected {
                return Err(Decline::new("tensor view operand"));
            }
            values.push(value);
        }
        let handle = self.call_runtime(symbol, &values)?;
        self.finish_collection(destination, (handle, Rep::Tensor))
    }

    fn tensor_transpose(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [receiver] = args else {
            return Err(Decline::new("tensor transpose arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor transpose receiver")?;
        let transposed = self
            .call_runtime(&abi::device::TENSOR_TRANSPOSE, &[handle])?
            .ok_or_else(|| Decline::new("tensor transpose result"))?;
        self.finish_collection(destination, (Some(transposed), Rep::Tensor))
    }

    fn tensor_slice(&mut self, destination: Option<&MirPlace>, args: &[MirOperand]) -> Lowered<()> {
        if !matches!(args.len(), 3 | 4) {
            return Err(Decline::new("tensor slice arity"));
        }
        let handle = self.tensor_receiver(&args[0], "tensor slice receiver")?;
        let mut bounds = Vec::with_capacity(4);
        for operand in &args[1..] {
            let (value, rep) = self.scalar(operand)?;
            if rep != Rep::Int {
                return Err(Decline::new("tensor slice bound"));
            }
            bounds.push(value);
        }
        let step = bounds
            .get(2)
            .copied()
            .unwrap_or_else(|| self.builder.ins().iconst(types::I64, 1));
        let view = self.call_runtime(
            &abi::device::TENSOR_SLICE,
            &[handle, bounds[0], bounds[1], step],
        )?;
        self.finish_collection(destination, (view, Rep::Tensor))
    }

    fn tensor_shift(&mut self, destination: Option<&MirPlace>, args: &[MirOperand]) -> Lowered<()> {
        let [receiver, shift] = args else {
            return Err(Decline::new("tensor shift arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor shift receiver")?;
        let (shift, shift_rep) = self.scalar(shift)?;
        if shift_rep != Rep::List {
            return Err(Decline::new("tensor shift offsets"));
        }
        let view = self
            .call_runtime(&abi::device::TENSOR_SHIFT, &[handle, shift])?
            .ok_or_else(|| Decline::new("tensor shift result"))?;
        self.finish_collection(destination, (Some(view), Rep::Tensor))
    }

    fn tensor_copy_into(&mut self, args: &[MirOperand]) -> Lowered<()> {
        let [destination, source] = args else {
            return Err(Decline::new("tensor copy-into arity"));
        };
        let (destination, destination_rep) = self.scalar(destination)?;
        let (source, source_rep) = self.scalar(source)?;
        if destination_rep != Rep::Tensor || source_rep != Rep::Tensor {
            return Err(Decline::new("tensor copy-into operands"));
        }
        self.call_runtime(&abi::device::TENSOR_COPY_INTO, &[destination, source])?;
        Ok(())
    }

    fn tensor_slice_view_copy_into(&mut self, args: &[MirOperand]) -> Lowered<()> {
        let [base, leading_index, leading_extent, source] = args else {
            return Err(Decline::new("tensor slice-view copy-into arity"));
        };
        let (base, base_rep) = self.scalar(base)?;
        let (source, source_rep) = self.scalar(source)?;
        if base_rep != Rep::Tensor || source_rep != Rep::Tensor {
            return Err(Decline::new("tensor slice-view copy-into operands"));
        }
        let (leading_index, index_rep) = self.scalar(leading_index)?;
        let (leading_extent, extent_rep) = self.scalar(leading_extent)?;
        if index_rep != Rep::Int || extent_rep != Rep::Int {
            return Err(Decline::new("tensor slice-view copy-into bounds"));
        }
        self.call_runtime(
            &abi::device::TENSOR_SLICE_VIEW_COPY_INTO,
            &[base, leading_index, leading_extent, source],
        )?;
        Ok(())
    }

    fn tensor_mean(&mut self, destination: Option<&MirPlace>, args: &[MirOperand]) -> Lowered<()> {
        let [receiver] = args else {
            return Err(Decline::new("tensor mean arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor mean receiver")?;
        let mean = self.call_runtime(&abi::device::TENSOR_MEAN, &[handle])?;
        self.finish_collection(destination, (mean, Rep::Float))
    }

    fn tensor_reshape_or_expand(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("tensor view arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor view receiver")?;
        let [_, shape] = args else {
            return Err(Decline::new("tensor reshape arity"));
        };
        let (shape, rep) = self.scalar(shape)?;
        if rep != Rep::List {
            return Err(Decline::new("tensor reshape shape"));
        }
        let symbol = if op == MirCollectionOp::TensorExpand {
            &abi::device::TENSOR_EXPAND
        } else {
            &abi::device::TENSOR_RESHAPE
        };
        let result = self.call_runtime(symbol, &[handle, shape])?;
        self.finish_collection(destination, (result, Rep::Tensor))
    }

    fn tensor_materialize(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("tensor view arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor view receiver")?;
        if args.len() != 1 {
            return Err(Decline::new("tensor materialize arity"));
        }
        let result = self.call_runtime(&abi::device::TENSOR_MATERIALIZE, &[handle])?;
        self.finish_collection(destination, (result, Rep::Tensor))
    }

    fn tensor_sparse_densify(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [receiver] = args else {
            return Err(Decline::new("sparse densify arity"));
        };
        let handle = self.tensor_receiver(receiver, "sparse densify receiver")?;
        self.finish_collection(destination, (Some(handle), Rep::Tensor))
    }

    fn tensor_sparse_nonzero_count(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [receiver] = args else {
            return Err(Decline::new("sparse nonzero-count arity"));
        };
        let handle = self.tensor_receiver(receiver, "sparse nonzero-count receiver")?;
        let count = self.call_runtime(&abi::device::SPARSE_NONZERO_COUNT, &[handle])?;
        self.finish_collection(destination, (count, Rep::Int))
    }

    fn tensor_rank(&mut self, destination: Option<&MirPlace>, args: &[MirOperand]) -> Lowered<()> {
        let [receiver] = args else {
            return Err(Decline::new("tensor rank arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor rank receiver")?;
        let rank = self.call_runtime(&abi::device::TENSOR_RANK, &[handle])?;
        self.finish_collection(destination, (rank, Rep::Int))
    }

    fn tensor_shape(&mut self, destination: Option<&MirPlace>, args: &[MirOperand]) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor shape shape"));
        };
        let handle = self.tensor_receiver(receiver, "tensor shape receiver")?;
        let extents = self
            .call_runtime(&abi::device::TENSOR_SHAPE, &[handle])?
            .ok_or_else(|| Decline::new("tensor shape result"))?;
        self.define_result(destination, Some(extents), Rep::List)
    }

    fn tensor_create(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [_, fill, shape] = args else {
            return Err(Decline::new("tensor create arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor create without destination"));
        };
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor create result type"));
        };
        let element = *element;
        let (shape, shape_rep) = self.scalar(shape)?;
        if shape_rep != Rep::List {
            return Err(Decline::new("tensor create shape operand"));
        }
        let kind = tensor_kind_code(self.state.input.types, element)
            .or_else(|| packed_tensor_kind_code(self.state.input.types, element));
        let Some(kind) = kind else {
            return self.tensor_create_lanes(destination, element, fill, shape);
        };
        let element_ty = MirType::semantic(element);
        let (fill, rep) = self.element_operand(fill, element_ty)?;
        let (tag, bits) = self.tensor_cell(fill, rep, element_ty, element, "tensor fill")?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(&abi::device::TENSOR_CREATE, &[tag, bits, shape, kind])?
            .ok_or_else(|| Decline::new("tensor create result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// A vector element of dense scalar lanes repeats its fill vector per cell
    /// through the lanes-aware bridge symbol; the storage keeps boxed vectors,
    /// as the interpreter's own construction does.
    fn tensor_create_lanes(
        &mut self,
        destination: &MirPlace,
        element: TypeId,
        fill: &MirOperand,
        shape: Value,
    ) -> Lowered<()> {
        let (lane_kind, lanes) =
            dense_vector_lanes(self.state.input.types, element).ok_or_else(|| {
                crate::lower::decline_not_yet!("tensor_create_element", "tensor create element")
            })?;
        let (fill_list, fill_rep) = self.scalar(fill)?;
        if fill_rep != Rep::List {
            return Err(crate::lower::decline_not_yet!(
                "tensor_create_vector_fill",
                "tensor create vector fill"
            ));
        }
        let lane_kind = self.builder.ins().iconst(types::I64, lane_kind);
        let lanes = self.builder.ins().iconst(types::I32, i64::from(lanes));
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_CREATE_LANES,
                &[fill_list, shape, lane_kind, lanes],
            )?
            .ok_or_else(|| Decline::new("tensor create result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    fn tensor_get(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [receiver, index] = args else {
            return Err(Decline::new("tensor get arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor get without destination"));
        };
        let element = self.tensor_element_type(receiver)?;
        // A read whose return type equals the tensor's own `T ∪ none` element
        // type is a direct element load, not a checked out-of-bounds read;
        // routing it through `TENSOR_GET_OPT` would double-wrap `none` into
        // `Some(none)`.
        let optional = matches!(
            resolve(self.state.input.types, call.return_ty.semantic_id()),
            Type::Option(_)
        ) && !self
            .state
            .input
            .types
            .equals(call.return_ty.semantic_id(), element);
        let handle = self.tensor_receiver(receiver, "tensor get receiver")?;
        if let Some((pointer, count)) = self.tensor_coordinate_array(index)? {
            let rep = rep_of(self.state.input.types, MirType::semantic(element))?;
            let bits = self
                .call_runtime(&abi::device::TENSOR_GET_COORDS, &[handle, pointer, count])?
                .ok_or_else(|| Decline::new("tensor coordinate get result"))?;
            let value = self.element_value(bits, rep);
            return self.define_result(destination, Some(value), rep);
        }
        let (index, index_rep) = self.scalar(index)?;
        if index_rep != Rep::List {
            return Err(Decline::new("tensor get index operand"));
        }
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
        // A vector element reads as a fresh list of its lane cells; only lanes the
        // bridge can carry as dense scalars qualify, and an optional read stays
        // declined.
        if matches!(resolve(self.state.input.types, element), Type::Vector(..))
            && (optional || dense_vector_lanes(self.state.input.types, element).is_none())
        {
            return Err(crate::lower::decline_not_yet!(
                "vector_tensor_element_read",
                "vector tensor element read"
            ));
        }
        // A packed element read stays declined: the widened integer carrier has no
        // optional crossing yet.
        if optional && packed_tensor_kind_code(self.state.input.types, element).is_some() {
            return Err(crate::lower::decline_not_yet!(
                "packed_tensor_optional_read",
                "packed tensor optional read"
            ));
        }
        if optional {
            let value = self
                .call_runtime(&abi::device::TENSOR_GET_OPT, &[handle, index])?
                .ok_or_else(|| Decline::new("optional tensor get result"))?;
            let format = self.state.input.types.complex_float_format(element);
            let value = if format.is_some() && format != Some(radix_types::FloatFormat::F64) {
                // The bridge boxes its complex pair as f64. Rebox only a present
                // payload with the declared format; none must remain a null option.
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                let present = self.builder.create_block();
                let zero = self.builder.ins().iconst(types::I64, 0);
                let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
                self.builder
                    .ins()
                    .brif(absent, done, &[BlockArg::Value(zero)], present, &[]);
                self.builder.switch_to_block(present);
                let bits = self
                    .call_runtime(&abi::OPT_BITS, &[value])?
                    .ok_or_else(|| Decline::new("optional tensor get payload"))?;
                let pair = self.complex_tensor_read_format(bits, element)?;
                let wrapped = self.wrap_some(pair, Rep::Complex)?;
                self.builder.ins().jump(done, &[BlockArg::Value(wrapped)]);
                self.builder.switch_to_block(done);
                self.builder.block_params(done)[0]
            } else {
                value
            };
            return self.define_result(destination, Some(value), Rep::Opt);
        }
        let rep = rep_of(self.state.input.types, MirType::semantic(element))?;
        let bits = self
            .call_runtime(&abi::device::TENSOR_GET, &[handle, index])?
            .ok_or_else(|| Decline::new("tensor get result"))?;
        // A decimal cell crosses as its raw stored carrier; rebuild the
        // decimal handle around it at the element's declared scale.
        let value = if rep == Rep::Dec {
            self.decimal_cell_from_raw(bits, element)?
        } else if rep == Rep::Complex {
            self.complex_tensor_read_format(bits, element)?
        } else {
            self.element_value(bits, rep)
        };
        self.define_result(destination, Some(value), rep)
    }

    fn tensor_set(&mut self, op: MirCollectionOp, args: &[MirOperand]) -> Lowered<()> {
        let [receiver, index, value] = args else {
            return Err(Decline::new("tensor set arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor set receiver")?;
        let element = self.tensor_element_type(receiver)?;
        let element_ty = MirType::semantic(element);
        let (value, rep) = self.element_operand(value, element_ty)?;
        let (tag, bits) = self.tensor_cell(value, rep, element_ty, element, "tensor cell store")?;
        if let Some((pointer, count)) = self.tensor_coordinate_array(index)? {
            self.call_runtime(
                &abi::device::TENSOR_SET_COORDS,
                &[handle, pointer, count, tag, bits],
            )?;
            return Ok(());
        }
        let (index, index_rep) = self.scalar(index)?;
        if index_rep != Rep::List {
            return Err(Decline::new("tensor set index operand"));
        }
        // WHY: a sparse store is its own operation; its coordinate failure keeps
        // the sparse text (`sparse index out of bounds`), not the dense store's
        // (`tensor set invalid index`). The check runs before the shared store,
        // so the dense runtime setter never reports a sparse failure and a
        // successful sparse write still lands in the same storage.
        if op == MirCollectionOp::SparseSet {
            self.validate_sparse_coordinates(handle, index)?;
        }
        self.call_runtime(&abi::device::TENSOR_SET, &[handle, index, tag, bits])?;
        Ok(())
    }

    /// Check a sparse store's coordinate list against the receiver's run-time
    /// shape, raising the sparse contract failures: a rank that differs from
    /// the shape's rank, a negative coordinate, or one at or past its axis
    /// extent.
    fn validate_sparse_coordinates(&mut self, handle: Value, coordinates: Value) -> Lowered<()> {
        use crate::lower::BlockArg;
        // WHY: read the rank and each axis extent directly instead of materializing
        // the shape list, so repeated sparse writes do not accumulate a fresh
        // arena list per store.
        let axes = self
            .call_runtime(&abi::device::TENSOR_RANK, &[handle])?
            .ok_or_else(|| Decline::new("sparse store rank"))?;
        let rank = self
            .call_runtime(&abi::LIST_LEN, &[coordinates])?
            .ok_or_else(|| Decline::new("sparse store coordinate count"))?;
        let rank_mismatch = self.builder.ins().icmp(IntCC::NotEqual, rank, axes);
        self.trap_if(
            rank_mismatch,
            radix_runtime_contract::sparsa::ERR_RANK_MISMATCH,
        )?;
        let header = self.builder.create_block();
        self.builder.append_block_param(header, types::I64);
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().jump(header, &[BlockArg::Value(zero)]);
        self.builder.switch_to_block(header);
        let axis = self.builder.block_params(header)[0];
        let more = self.builder.ins().icmp(IntCC::SignedLessThan, axis, rank);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let coordinate = self
            .call_runtime(&abi::LIST_GET, &[coordinates, axis])?
            .ok_or_else(|| Decline::new("sparse store coordinate"))?;
        let negative = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, coordinate, 0);
        self.trap_if(negative, radix_runtime_contract::sparsa::ERR_NEGATIVE_INDEX)?;
        let extent_axis = self.builder.ins().ireduce(types::I32, axis);
        let extent = self
            .call_runtime(&abi::device::TENSOR_EXTENT, &[handle, extent_axis])?
            .ok_or_else(|| Decline::new("sparse store extent"))?;
        let outside = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, coordinate, extent);
        self.trap_if(
            outside,
            radix_runtime_contract::sparsa::ERR_INDEX_OUT_OF_BOUNDS,
        )?;
        let next = self.builder.ins().iadd_imm_s(axis, 1);
        self.builder.ins().jump(header, &[BlockArg::Value(next)]);
        self.builder.switch_to_block(done);
        Ok(())
    }

    fn tensor_fill(&mut self, destination: Option<&MirPlace>, args: &[MirOperand]) -> Lowered<()> {
        let [receiver, fill] = args else {
            return Err(Decline::new("tensor fill arity"));
        };
        let handle = self.tensor_receiver(receiver, "tensor fill receiver")?;
        let element = self.tensor_element_type(receiver)?;
        if record_tensor_kind_code(self.state.input.types, element).is_some() {
            return Err(crate::lower::decline_not_yet!(
                "tensor_fill_record_element",
                "tensor fill record element"
            ));
        }
        // A constant fill operand is never a tensor or vector source, so it is the
        // scalar mode outright: `operand_type` declines operands without storage.
        if !matches!(fill, MirOperand::Constant(..)) {
            let fill_ty_id = self.operand_type(fill)?.semantic_id();
            if let Type::Tensor(fill_element, _) = resolve(self.state.input.types, fill_ty_id) {
                let fill_element = *fill_element;
                return self.tensor_fill_broadcast(
                    destination,
                    handle,
                    element,
                    fill,
                    fill_element,
                );
            }
            if matches!(
                resolve(self.state.input.types, fill_ty_id),
                Type::Vector(..)
            ) {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_fill_vector_element",
                    "tensor fill vector element"
                ));
            }
        }
        let element_ty = MirType::semantic(element);
        let (value, rep) = self.element_operand(fill, element_ty)?;
        let (tag, bits) = self.tensor_cell(value, rep, element_ty, element, "tensor fill")?;
        let copy = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(destination.is_some()));
        let filled = self.call_runtime(&abi::device::TENSOR_FILL, &[handle, tag, bits, copy])?;
        self.finish_collection(destination, (filled, Rep::Tensor))
    }

    /// Row broadcast fill with AIR `Fill` shape semantics: both elements must match
    /// the same dense scalar kind while the runtime enforces the shape rule.
    fn tensor_fill_broadcast(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        element: TypeId,
        fill: &MirOperand,
        fill_element: TypeId,
    ) -> Lowered<()> {
        if tensor_kind_code(self.state.input.types, element).is_none() || fill_element != element {
            return Err(Decline::new("tensor fill broadcast element"));
        }
        let (fill_handle, fill_rep) = self.scalar(fill)?;
        if fill_rep != Rep::Tensor {
            return Err(Decline::new("tensor fill broadcast operand"));
        }
        let copy = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(destination.is_some()));
        let filled =
            self.call_runtime(&abi::device::TENSOR_FILL_ROW, &[handle, fill_handle, copy])?;
        self.finish_collection(destination, (filled, Rep::Tensor))
    }

    fn tensor_flatten(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor flatten shape"));
        };
        let Type::Array(element) = self.state.input.types.get(call.return_ty.semantic_id()) else {
            return Err(Decline::new("tensor flatten result type"));
        };
        let element = *element;
        self.tensor_to_list(destination, receiver, element)
    }

    fn tensor_from_flat(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (flat, shape, fill) = match args {
            [_, flat, shape] => (flat, shape, None),
            [_, flat, shape, fill] => (flat, shape, Some(fill)),
            _ => return Err(Decline::new("tensor from flat arity")),
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor from flat without destination"));
        };
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor from flat result type"));
        };
        let element = *element;
        let (list, list_rep) = self.scalar(flat)?;
        if list_rep != Rep::List {
            return Err(Decline::new("tensor from flat source"));
        }
        let extents = self.tensor_extents(call.return_ty, Some(shape), "tensor from flat")?;
        if matches!(resolve(self.state.input.types, element), Type::Struct(_)) {
            if fill.is_some() {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_from_flat_padded_record",
                    "tensor from flat padded record"
                ));
            }
            let element = self.builder.ins().iconst(types::I64, i64::from(element.0));
            let handle = self
                .call_runtime(
                    &abi::device::TENSOR_FROM_FLAT_RECORD,
                    &[list, extents, element],
                )?
                .ok_or_else(|| Decline::new("tensor from flat result"))?;
            let handle = self.finish_tensor_flat_conversion(handle)?;
            return self.define_result(destination, Some(handle), Rep::Tensor);
        }
        let optional_kind = optional_tensor_kind_code(self.state.input.types, element);
        let packed_kind = packed_tensor_kind_code(self.state.input.types, element);
        if tensor_kind_code(self.state.input.types, element).is_none()
            && self
                .state
                .input
                .types
                .complex_float_format(element)
                .is_none()
            && optional_kind.is_none()
            && packed_kind.is_none()
        {
            return self.tensor_from_flat_lanes(destination, element, list, extents, fill);
        }
        let kind = self.tensor_from_flat_element_kind(element, optional_kind, packed_kind)?;
        let (fill_tag, fill_bits, flags) = self.tensor_from_flat_fill(element, fill)?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let flags_value = self.builder.ins().iconst(types::I32, flags);
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_FROM_FLAT,
                &[list, extents, kind, fill_tag, fill_bits, flags_value],
            )?
            .ok_or_else(|| Decline::new("tensor from flat result"))?;
        // The exact form fails on a count mismatch as any conversion does; the padded
        // form has no recoverable failure.
        let handle = if flags == 0 {
            self.finish_tensor_flat_conversion(handle)?
        } else {
            handle
        };
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// A vector element of dense scalar lanes crosses as a list of lane lists; the
    /// exact-count contract matches the scalar symbol, including the recoverable
    /// count mismatch. A padded fill cannot carry a vector cell, so that form
    /// declines by name.
    fn tensor_from_flat_lanes(
        &mut self,
        destination: &MirPlace,
        element: TypeId,
        list: Value,
        extents: Value,
        fill: Option<&MirOperand>,
    ) -> Lowered<()> {
        let (lane_kind, lanes) =
            dense_vector_lanes(self.state.input.types, element).ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "tensor_from_flat_element",
                    "tensor from flat element"
                )
            })?;
        if fill.is_some() {
            return Err(crate::lower::decline_not_yet!(
                "tensor_from_flat_padded_vector",
                "tensor from flat padded vector"
            ));
        }
        let lane_kind = self.builder.ins().iconst(types::I64, lane_kind);
        let lanes = self.builder.ins().iconst(types::I32, i64::from(lanes));
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_FROM_FLAT_LANES,
                &[list, extents, lane_kind, lanes],
            )?
            .ok_or_else(|| Decline::new("tensor from flat result"))?;
        let handle = self.finish_tensor_flat_conversion(handle)?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    fn tensor_from_flat_element_kind(
        &self,
        element: TypeId,
        optional_kind: Option<i64>,
        packed_kind: Option<i64>,
    ) -> Lowered<i64> {
        // A `d64` list element is a decimal handle; the bridge applies the store policy
        // and stores the raw carrier, so the tensor kind is the carrier's `i64`.
        if let Some(kind) = optional_kind.or(packed_kind) {
            return Ok(kind);
        }
        if Self::element_is_param_decimal(self.state.input.types, element) {
            return Err(crate::lower::decline_not_yet!(
                "param_decimal_tensor_flat",
                "parameterized decimal tensor from flat"
            ));
        }
        if Self::element_is_decimal(self.state.input.types, element) {
            return tensor_kind_code(self.state.input.types, element).ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "decimal_tensor_from_flat_element",
                    "decimal tensor from flat element"
                )
            });
        }
        if self
            .state
            .input
            .types
            .complex_float_format(element)
            .is_some()
        {
            return Ok(tensor_kind_code(self.state.input.types, element)
                .unwrap_or(abi::device::TENSOR_KIND_CF64));
        }
        self.flat_kind(element, "tensor from flat")
    }

    fn tensor_from_flat_fill(
        &mut self,
        element: TypeId,
        fill: Option<&MirOperand>,
    ) -> Lowered<(Value, Value, i64)> {
        let Some(fill) = fill else {
            return Ok((
                self.builder.ins().iconst(types::I32, 0),
                self.builder.ins().iconst(types::I64, 0),
                0,
            ));
        };
        let element_ty = MirType::semantic(element);
        let (value, rep) = self.element_operand(fill, element_ty)?;
        let tag = self.cell_tag_value(rep, element_ty)?;
        let bits = self.element_bits_unpinned(value, rep)?;
        Ok((tag, bits, 1))
    }

    fn finish_tensor_flat_conversion(&mut self, handle: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        self.finish_conversion(
            handle,
            Some((
                failed,
                convert::Failure::Call(&abi::device::TENSOR_FLAT_FAILURE, label::LIST, "tensor"),
            )),
            None,
            Rep::Tensor,
            None,
        )
    }

    /// Validate an existing rank-1 dense scalar tensor backing as a zero-copy compact
    /// field view (`tensor<T, [N]> ↦ field<D, T>`), returning the exact same handle on
    /// success without allocating or copying.
    pub(in crate::lower) fn compact_field_view_convert(
        &mut self,
        destination: Option<&MirPlace>,
        argument: &MirOperand,
        domain: &radix_types::SpaceRef,
        element: TypeId,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("compact field view conversion destination"));
        };
        let Some(kind) = radix_types::compact_field_element_kind(self.state.input.types, element)
        else {
            return Err(crate::lower::decline_not_yet!(
                "field_element",
                "domain-indexed field element"
            ));
        };
        if radix_types::space_mapping::is_mapping_ref(domain, self.state.input.types) {
            return Err(crate::lower::decline_not_yet!(
                "field_mapping_domain",
                "mapping domain-indexed field"
            ));
        }
        let spec = self
            .state
            .input
            .types
            .resolve_space_ref_domain_readonly(domain)
            .ok()
            .flatten()
            .ok_or_else(|| Decline::new("compact field domain missing"))?;
        let metrics = spec
            .metrics_with_budget(self.state.input.types, radix_types::EXACT_COUNT_BUDGET)
            .map_err(|_| Decline::new("compact field domain metrics unavailable"))?;
        let radix_types::SpaceCardinality::Exact(count) = metrics.cardinality else {
            return Err(Decline::new("compact field domain cardinality deferred"));
        };
        let expected_len = count
            .to_u128()
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| Decline::new("compact field length overflows host index range"))?;
        let elem_bytes = i64::try_from(kind.elem_bytes())
            .map_err(|_| Decline::new("compact field element size overflow"))?;
        let elem_align = i64::try_from(kind.elem_align())
            .map_err(|_| Decline::new("compact field element alignment overflow"))?;
        let kind_code = match kind.backing_scalar_kind() {
            Some(radix_types::CompactScalarFieldKind::F32) => abi::device::DENSE_KIND_F32,
            Some(radix_types::CompactScalarFieldKind::F64) => abi::device::DENSE_KIND_F64,
            Some(radix_types::CompactScalarFieldKind::I32) => abi::device::DENSE_KIND_I32,
            Some(radix_types::CompactScalarFieldKind::I64) => abi::device::DENSE_KIND_I64,
            Some(radix_types::CompactScalarFieldKind::U8) => abi::device::DENSE_KIND_U8,
            Some(radix_types::CompactScalarFieldKind::U32) => abi::device::DENSE_KIND_U32,
            Some(radix_types::CompactScalarFieldKind::U64) => abi::device::DENSE_KIND_U64,
            Some(radix_types::CompactScalarFieldKind::Bool) => abi::device::DENSE_KIND_BOOL,
            None => abi::device::TENSOR_KIND_OPT,
        };
        #[expect(
            clippy::cast_possible_wrap,
            reason = "runtime interprets cardinality_limit as u64 bit pattern"
        )]
        let cardinality_limit = kind.validation_cardinality_limit() as i64;
        let handle = self.tensor_receiver(argument, "compact field view receiver")?;
        let kind_val = self.builder.ins().iconst(types::I64, kind_code);
        let len_val = self.builder.ins().iconst(types::I64, expected_len);
        let bytes_val = self.builder.ins().iconst(types::I64, elem_bytes);
        let align_val = self.builder.ins().iconst(types::I64, elem_align);
        let limit_val = self.builder.ins().iconst(types::I64, cardinality_limit);
        let validated = self
            .call_runtime(
                &abi::device::TENSOR_VALIDATE_COMPACT_FIELD,
                &[handle, kind_val, len_val, bytes_val, align_val, limit_val],
            )?
            .ok_or_else(|| Decline::new("compact field view validation result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, validated, zero);
        let value = self.finish_conversion(
            validated,
            Some((
                failed,
                convert::Failure::Call(&abi::device::COMPACT_FIELD_FAILURE, label::TENSOR, "field"),
            )),
            None,
            Rep::Tensor,
            None,
        )?;
        self.define_result(destination, Some(value), Rep::Tensor)
    }

    /// Validate an observation record's `(values, valid)` backing as a zero-copy
    /// rectangular masked field view (`record<values: tensor<T, S>, valid: tensor<bool, S>>
    /// ↦ field<D, T, via masked>`), returning the exact same record handle on success.
    pub(in crate::lower) fn masked_field_view_convert(
        &mut self,
        destination: Option<&MirPlace>,
        argument: &MirOperand,
        domain: &radix_types::SpaceRef,
        element: TypeId,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("masked field view conversion destination"));
        };
        let Some(kind) = radix_types::compact_scalar_field_kind(self.state.input.types, element)
        else {
            return Err(crate::lower::decline_not_yet!(
                "field_element",
                "domain-indexed field element"
            ));
        };
        let layout = radix_types::masked_field_domain_layout(self.state.input.types, domain, kind)
            .map_err(|err| match err {
                radix_types::MaskedFieldDomainError::MappingDomain => {
                    crate::lower::decline_not_yet!(
                        "field_mapping_domain",
                        "mapping domain-indexed field"
                    )
                }
                radix_types::MaskedFieldDomainError::NotPositional => {
                    crate::lower::decline_not_yet!(
                        "masked_field_domain",
                        "masked domain-indexed field requires a positional rectangular domain"
                    )
                }
                radix_types::MaskedFieldDomainError::LayoutInvalid => {
                    Decline::new("masked field domain layout exceeds host budget")
                }
            })?;
        let elem_bytes = i64::try_from(kind.elem_bytes())
            .map_err(|_| Decline::new("masked field element size overflow"))?;
        let elem_align = i64::try_from(kind.elem_align())
            .map_err(|_| Decline::new("masked field element alignment overflow"))?;
        let kind_code = match kind {
            radix_types::CompactScalarFieldKind::F32 => abi::device::DENSE_KIND_F32,
            radix_types::CompactScalarFieldKind::F64 => abi::device::DENSE_KIND_F64,
            radix_types::CompactScalarFieldKind::I32 => abi::device::DENSE_KIND_I32,
            radix_types::CompactScalarFieldKind::I64 => abi::device::DENSE_KIND_I64,
            radix_types::CompactScalarFieldKind::U8 => abi::device::DENSE_KIND_U8,
            radix_types::CompactScalarFieldKind::U32 => abi::device::DENSE_KIND_U32,
            radix_types::CompactScalarFieldKind::U64 => abi::device::DENSE_KIND_U64,
            radix_types::CompactScalarFieldKind::Bool => abi::device::DENSE_KIND_BOOL,
        };
        let (record, rep) = self.scalar(argument)?;
        if rep != Rep::Record {
            return Err(Decline::new("masked field view receiver must be a record"));
        }
        // `slots.rs::anonymous_fields` sorts record fields alphabetically:
        // slot 0 = "valid", slot 1 = "values".
        let valid_handle = self.inline_record_get(record, 0)?;
        let values_handle = self.inline_record_get(record, 1)?;
        let mut shape_vals = Vec::with_capacity(layout.shape.len());
        for dim in layout.shape {
            let dim_i64 =
                i64::try_from(dim).map_err(|_| Decline::new("masked field extent overflow"))?;
            shape_vals.push(self.builder.ins().iconst(types::I64, dim_i64));
        }
        let (shape_ptr, shape_len) = self.lower_word_array(&shape_vals)?;
        let ptr_ty = self.state.pointer;
        let (mask_ptr, mask_len) = if layout.mask_bits.is_empty() {
            (
                self.builder.ins().iconst(ptr_ty, 0),
                self.builder.ins().iconst(types::I64, 0),
            )
        } else {
            let data = self.state.string_data(&layout.mask_bits)?;
            let global = self
                .state
                .module
                .declare_data_in_func(data, self.builder.func);
            (
                self.builder.ins().symbol_value(ptr_ty, global),
                self.builder
                    .ins()
                    .iconst(types::I64, layout.mask_bits.len() as i64),
            )
        };
        let kind_val = self.builder.ins().iconst(types::I64, kind_code);
        let bytes_val = self.builder.ins().iconst(types::I64, elem_bytes);
        let align_val = self.builder.ins().iconst(types::I64, elem_align);
        let ok = self
            .call_runtime(
                &abi::device::TENSOR_VALIDATE_MASKED_FIELD,
                &[
                    values_handle,
                    valid_handle,
                    kind_val,
                    bytes_val,
                    align_val,
                    shape_ptr,
                    shape_len,
                    mask_ptr,
                    mask_len,
                ],
            )?
            .ok_or_else(|| Decline::new("masked field view validation result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, ok, zero);
        let value = self.finish_conversion(
            record,
            Some((
                failed,
                convert::Failure::Call(&abi::device::MASKED_FIELD_FAILURE, "record", "field"),
            )),
            None,
            Rep::Record,
            None,
        )?;
        self.define_result(destination, Some(value), Rep::Record)
    }

    /// Expose a validated rectangular masked field's underlying observation record
    /// (`field<D, T, via masked> ↦ record<values: tensor<T, S>, valid: tensor<bool, S>>`).
    pub(in crate::lower) fn masked_field_to_record_convert(
        &mut self,
        destination: Option<&MirPlace>,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new(
                "masked field to record conversion destination",
            ));
        };
        let (record, rep) = self.scalar(argument)?;
        if rep != Rep::Record {
            return Err(Decline::new("masked field receiver must be a record"));
        }
        self.define_result(destination, Some(record), Rep::Record)
    }

    fn tensor_receiver(&mut self, operand: &MirOperand, reason: &'static str) -> Lowered<Value> {
        let (handle, rep) = self.scalar(operand)?;
        if rep == Rep::Record
            && let Ok(ty) = self.operand_type(operand)
            && matches!(
                resolve(self.state.input.types, ty.semantic_id()),
                Type::Field {
                    layout: radix_types::FieldLayout::Masked,
                    ..
                }
            )
        {
            // `slots.rs::anonymous_fields` sorts record fields alphabetically:
            // slot 0 = "valid", slot 1 = "values".
            return self.inline_record_get(handle, 1);
        }
        if rep != Rep::Tensor {
            return Err(Decline::new(reason));
        }
        Ok(handle)
    }

    /// Project a field path through nullable record carriers, preserving absence
    /// for the shape runtime, which skips only obligations that use `none`.
    fn shape_optional_field_path(&mut self, operand: &MirOperand) -> Lowered<Option<Value>> {
        let MirOperand::Place(place) = operand else {
            return Ok(None);
        };
        if place.projections.is_empty()
            || !place
                .projections
                .iter()
                .all(|p| matches!(p, MirProjection::Field(_)))
        {
            return Ok(None);
        }
        let base = MirPlace {
            base: place.base.clone(),
            projections: Vec::new(),
        };
        let mut ty = self.place_type(&base)?;
        let mut crosses_optional = false;
        for projection in &place.projections {
            if let Some(inner) = self.state.input.types.nullable_inner(ty.semantic_id()) {
                crosses_optional = true;
                ty = MirType::semantic(inner);
            }
            let Ok(next) = self.projected_type(ty, projection) else {
                return Ok(None);
            };
            ty = next;
        }
        if !crosses_optional {
            return Ok(None);
        }

        let previous = self.optional_reads.enter_raw();
        let base_operand = MirOperand::Place(base.clone());
        let read = self.scalar(&base_operand);
        self.optional_reads.restore(previous);
        let (mut value, mut rep) = read?;
        let mut ty = self.place_type(&base)?;
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);
        for projection in &place.projections {
            if let Some(inner) = self.state.input.types.nullable_inner(ty.semantic_id()) {
                if rep != Rep::Opt {
                    return Err(Decline::new("optional shape field representation"));
                }
                let present = self.builder.create_block();
                let zero = self.builder.ins().iconst(types::I64, 0);
                let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
                self.builder
                    .ins()
                    .brif(absent, done, &[BlockArg::Value(zero)], present, &[]);
                self.builder.switch_to_block(present);
                let bits = self
                    .call_runtime(&abi::OPT_BITS, &[value])?
                    .ok_or_else(|| Decline::new("optional shape field payload"))?;
                ty = MirType::semantic(inner);
                rep = rep_of(self.state.input.types, ty)?;
                value = self.element_value(bits, rep);
            }
            let bits = self.read_projection_bits(projection, value, rep, ty)?;
            ty = self.projected_type(ty, projection)?;
            rep = rep_of(self.state.input.types, ty)?;
            value = self.element_value(bits, rep);
        }
        // This box and its list are temporary call arguments. The source
        // record retains the tensor, so unlike a long-lived aggregate this
        // must not add a permanent tensor-registry pin.
        let optional = match rep {
            Rep::Opt => value,
            Rep::Tensor => {
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_TENSOR);
                self.call_runtime(&abi::OPT_SOME, &[tag, value])?
                    .ok_or_else(|| Decline::new("optional shape tensor box"))?
            }
            _ => return Err(Decline::new("optional shape field is not a tensor")),
        };
        self.builder.ins().jump(done, &[BlockArg::Value(optional)]);
        self.builder.switch_to_block(done);
        Ok(Some(self.builder.block_params(done)[0]))
    }

    /// Pass a serialized descriptor and the call's tagged operands to a shape bridge symbol.
    ///
    /// Each operand becomes one tagged cell of a fresh argument list, in order, so a descriptor's
    /// argument indexes name the same operands the interpreter's expression evaluator reads.
    fn shape_bridge_call(
        &mut self,
        symbol: &abi::RuntimeSymbol,
        bytes: &[u8],
        args: &[MirOperand],
        guard_optional_fields: bool,
    ) -> Lowered<Option<Value>> {
        let data = self.state.string_data(bytes)?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let descriptor = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self.builder.ins().iconst(
            types::I64,
            i64::try_from(bytes.len()).map_err(|_| Decline::new("shape descriptor length"))?,
        );
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for argument in args {
            if guard_optional_fields
                && let Some(value) = self.shape_optional_field_path(argument)?
            {
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_OPT);
                self.push_list_element(list, tag, value, Rep::Opt)?;
                continue;
            }
            // Only a plain parameter read needs the box. Projected operands may contain index
            // expressions that must retain ordinary optional-parameter read semantics.
            let raw = matches!(argument, MirOperand::Place(place) if place.projections.is_empty());
            let previous = self.optional_reads.enter_raw_if(raw);
            let read = self.scalar(argument);
            self.optional_reads.restore(previous);
            let (value, rep) = read?;
            // Shape scalars must retain u64's unsigned tag, including its high bit.
            let tag = match self.operand_type(argument) {
                Ok(ty) => self.cell_tag_value(rep, ty)?,
                Err(_)
                    if matches!(
                        argument,
                        MirOperand::Constant(radix_mir_core::MirConstant::UInt(_))
                    ) =>
                {
                    self.builder.ins().iconst(types::I32, abi::TAG_U64)
                }
                Err(_) => self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::element_tag(rep)?),
            };
            self.push_list_element(list, tag, value, rep)?;
        }
        self.call_runtime(symbol, &[descriptor, length, list])
    }

    /// Evaluate one runtime shape extent from the call's operands.
    ///
    /// The runtime helper returns the exact `u64` extent. Integer destinations keep the exact
    /// integer without passing through `f64`; float destinations (such as AIR shape-size ratios)
    /// convert the unsigned extent directly with `fcvt_from_uint`.
    pub(in crate::lower) fn tensor_shape_size(
        &mut self,
        destination: Option<&MirPlace>,
        expression: &radix_mir_core::MirShapeExpr,
        args: &[MirOperand],
        return_ty: MirType,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("shape size without destination"));
        };
        // Field axes read through projected operands, so the bridge sees only tensor handles.
        let (expression, args) = crate::abi::project_shape_size(expression, args)
            .ok_or_else(|| Decline::new("field-axis shape size over a non-place operand"))?;
        let bytes = crate::abi::encode_shape_size(&expression)
            .ok_or_else(|| Decline::new("field-axis shape size"))?;
        let extent = self
            .shape_bridge_call(&abi::device::TENSOR_SHAPE_SIZE, &bytes, &args, false)?
            .ok_or_else(|| Decline::new("tensor shape size result"))?;
        match rep_of(self.state.input.types, return_ty)? {
            Rep::Float => {
                let float = self.builder.ins().fcvt_from_uint(types::F64, extent);
                self.define_result(destination, Some(float), Rep::Float)
            }
            Rep::Int => {
                if self.int_carriers.is_wide_slot(Self::base_slot(destination)) {
                    let wide = self.builder.ins().uextend(types::I128, extent);
                    self.define_result(destination, Some(wide), Rep::Int)
                } else {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let overflow = self.builder.ins().icmp(IntCC::SignedLessThan, extent, zero);
                    self.trap_if(overflow, trap_text::NUMERUS_OVERFLOW)?;
                    self.define_result(destination, Some(extent), Rep::Int)
                }
            }
            _ => Err(Decline::new("tensor shape size destination representation")),
        }
    }

    /// Evaluate one serialized shape-check obligation set against the call's operands. A failing
    /// check returns a text handle that a following `TryCall` routes to its error edge; if the
    /// check is not immediately guarding a failable call, the lowering keeps the fatal behavior.
    pub(in crate::lower) fn tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        args: &[MirOperand],
    ) -> Lowered<()> {
        // Field axes read through projected operands, so the bridge sees only tensor handles.
        let (check, args) = crate::abi::project_shape_check(check, args)
            .ok_or_else(|| Decline::new("field-axis shape check over a non-place operand"))?;
        let bytes = crate::abi::encode_shape_check(&check)
            .ok_or_else(|| Decline::new("field-axis shape check"))?;
        let error = self
            .shape_bridge_call(&abi::device::TENSOR_SHAPE_CHECK, &bytes, &args, true)?
            .ok_or_else(|| Decline::new("tensor shape check result"))?;
        self.device.shape_error.arm(error);
        Ok(())
    }
}

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tensor_test;
