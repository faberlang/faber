//! List and shared sequence collection-operation lowering.

use crate::abi;
use crate::lower::{
    BitsWidth, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirCollectionOp,
    MirOperand, MirPlace, NumericWidth, Primitive, Rep, Type, Value, rep_of, resolve, trap_text,
    types,
};

impl FunctionLower<'_, '_> {
    pub(in crate::lower) fn collection_topk(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        kind: Value,
        handle: Value,
    ) -> Lowered<()> {
        let [_, count, direction] = args else {
            return Err(Decline::new("topk arity"));
        };
        let (count_value, count_rep) = self.scalar(count)?;
        let count = self.integer_index_for_operand(count, count_value, count_rep)?;
        let (direction, rep) = self.scalar(direction)?;
        if rep != Rep::Bool {
            return Err(Decline::new("topk direction"));
        }
        let result = self.call_runtime(&abi::LIST_TOPK, &[kind, handle, count, direction])?;
        self.finish_collection(destination, (result, Rep::Tuple))
    }

    /// Read runtime length even for a discarded result.
    pub(super) fn collection_length_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let length = self.call_runtime(&abi::LIST_LEN, &[handle])?;
        self.finish_collection(destination, (length, Rep::Int))
    }

    /// Text/list emptiness uses the corresponding length ABI.
    pub(super) fn collection_is_empty_sequence(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let symbol = if rep == Rep::Text {
            &abi::TEXT_LEN
        } else {
            &abi::LIST_LEN
        };
        let length = self
            .call_runtime(symbol, &[handle])?
            .ok_or_else(|| Decline::new("length result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let empty = self.builder.ins().icmp(IntCC::Equal, length, zero);
        self.finish_collection(destination, (Some(empty), Rep::Bool))
    }

    /// Numeric modes apply min/max bounds elementwise.
    pub(super) fn collection_minimum_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, bound] = args else {
            return Err(Decline::new("list extremum arity"));
        };
        let element = self.element_type(self.operand_type(receiver)?)?;
        let element_rep = rep_of(self.state.input.types, element)?;
        let (bound, bound_rep) = self.scalar(bound)?;
        if bound_rep != element_rep {
            return Err(Decline::new("list extremum bound representation"));
        }
        let mode = match (element_rep, op == MirCollectionOp::Minimum) {
            (Rep::Int, true) => 0,
            (Rep::Int, false) => 1,
            (Rep::Float, true) => 2,
            (Rep::Float, false) => 3,
            _ => return Err(Decline::new("list extremum over a non-number list")),
        };
        let bound = self.element_bits(bound, element_rep)?;
        let mode = self.builder.ins().iconst(types::I32, mode);
        let result = self.call_runtime(&abi::LIST_EXTREMUM, &[handle, bound, mode])?;
        self.finish_collection(destination, (result, Rep::List))
    }

    /// Windows return lists; scalar indices need a destination for decoding.
    pub(super) fn collection_index_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, index] = args else {
            return Err(Decline::new("index arity"));
        };
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep == Rep::Tuple {
            let window = self
                .call_runtime(&abi::LIST_RANGE, &[handle, index_val])?
                .ok_or_else(|| Decline::new("list window result"))?;
            let Some(destination) = destination else {
                return Ok(());
            };
            return self.define_result(destination, Some(window), Rep::List);
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        let Some(destination) = destination else {
            return Err(Decline::new("index without destination"));
        };
        let element = self.place_type(destination)?;
        let element_rep = rep_of(self.state.input.types, element)?;
        let list_element = self.element_type(self.operand_type(&args[0])?)?;
        let result = if element_rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, list_element.semantic_id()),
                Type::Primitive(Primitive::Value | Primitive::Json)
            ) {
            let found = self
                .call_runtime(&abi::LIST_GET_OPT_FLAT, &[handle, index])?
                .ok_or_else(|| Decline::new("list get result"))?;
            (Some(found), Rep::Opt)
        } else if element_rep == Rep::Opt
            && rep_of(self.state.input.types, list_element)? != Rep::Opt
        {
            let found = self
                .call_runtime(&abi::LIST_GET_OPT, &[handle, index])?
                .ok_or_else(|| Decline::new("list get result"))?;
            (Some(found), Rep::Opt)
        } else {
            let bits = self
                .call_runtime(&abi::LIST_GET, &[handle, index])?
                .ok_or_else(|| Decline::new("list get result"))?;
            (Some(self.element_value(bits, element_rep)), element_rep)
        };
        self.finish_collection(Some(destination), result)
    }

    /// Create a checked byte view; null on bad bounds becomes the alternate exit.
    /// Construct a prevalidated zero-copy byte view over a tagged `(kind, handle)` carrier.
    ///
    /// The MIR checked helper has already validated `0 <= off <= len` and `size <= len - off`
    /// against the receiver's visible length, so this calls `BYTE_LIST_VIEW` only on success
    /// with no null-to-fault trap.
    pub(in crate::lower) fn collection_byte_view_checked(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        kind: i64,
        handle: Value,
    ) -> Lowered<()> {
        let kind = self.builder.ins().iconst(types::I64, kind);
        self.collection_byte_view_checked_with_kind(destination, args, kind, handle)
    }

    pub(super) fn collection_byte_view_checked_with_kind(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        kind: Value,
        handle: Value,
    ) -> Lowered<()> {
        let [_, offset] = args else {
            return Err(Decline::new("byte view arity"));
        };
        let (offset, offset_rep) = self.scalar(offset)?;
        if offset_rep != Rep::Int {
            return Err(Decline::new("byte view offset representation"));
        }
        let Some(destination) = destination else {
            return Err(Decline::new("byte view without destination"));
        };
        let size = super::super::byte_view_size(
            self.state.input.types,
            self.place_type(destination)?.semantic_id(),
        )
        .ok_or_else(|| Decline::new("byte view static size"))?;
        let size = i64::try_from(size).map_err(|_| Decline::new("byte view static size"))?;
        let size = self.builder.ins().iconst(types::I64, size);
        let view = self
            .call_runtime(&abi::BYTE_LIST_VIEW, &[kind, handle, offset, size])?
            .ok_or_else(|| Decline::new("byte view result"))?;
        let window_kind = self.builder.ins().iconst(types::I64, 2);
        self.define_byte_ref_result(destination, window_kind, view)
    }

    /// Visible length of a checked byte-view descriptor via the carrier-aware length helper.
    pub(super) fn collection_length_byte_view(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let kind = self.builder.ins().iconst(types::I64, 2);
        let length = self
            .call_runtime(&abi::BYTE_LIST_LEN, &[kind, handle])?
            .ok_or_else(|| Decline::new("byte view length"))?;
        self.finish_collection(destination, (Some(length), Rep::Int))
    }

    /// Read one byte through a checked view's static window.
    pub(super) fn collection_index_byte_view(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, index] = args else {
            return Err(Decline::new("byte view index arity"));
        };
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep != Rep::Int {
            return Err(Decline::new("byte view index representation"));
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        let size = super::super::byte_view_size(
            self.state.input.types,
            self.operand_type(&args[0])?.semantic_id(),
        )
        .ok_or_else(|| Decline::new("byte view static size"))?;
        let size = i64::try_from(size).map_err(|_| Decline::new("byte view static size"))?;
        let limit = self.builder.ins().iconst(types::I64, size);
        let outside = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, index, limit);
        self.trap_if(outside, trap_text::LIST_INDEX_OUT_OF_BOUNDS)?;
        let Some(destination) = destination else {
            return Err(Decline::new("byte view index without destination"));
        };
        let bits = self
            .call_runtime(&abi::BYTE_VIEW_GET, &[handle, index])?
            .ok_or_else(|| Decline::new("byte view get result"))?;
        self.finish_collection(Some(destination), (Some(bits), Rep::Bits(BitsWidth::B8)))
    }

    /// Guard literal capacity before any append-like operation; computed capacities decline.
    pub(in crate::lower) fn guard_bounded_append(
        &mut self,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        if let Type::BoundedArray { capacity, .. }
        | Type::BoundedQueue { capacity, .. }
        | Type::BoundedStack { capacity, .. }
        | Type::BoundedBytes { capacity } = self.referent(self.operand_type(receiver)?)
        {
            let radix_types::IndexExpr::Literal(bound) =
                self.state.input.types.get_index(*capacity)
            else {
                return Err(crate::lower::decline_not_yet!(
                    "append_to_a_list_of_computed_capacity",
                    "append to a list of computed capacity"
                ));
            };
            let bound = i64::try_from(*bound).map_err(|_| Decline::new("bounded list capacity"))?;
            let len_sym = if self
                .operand_rep(receiver)
                .is_ok_and(|rep| rep == Rep::PackedBytes)
            {
                &abi::PACKED_BYTE_LIST_LEN
            } else {
                &abi::LIST_LEN
            };
            let live = self
                .call_runtime(len_sym, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let limit = self.builder.ins().iconst(types::I64, bound);
            let full = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, live, limit);
            self.trap_if(full, trap_text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY)?;
        }
        Ok(())
    }

    /// Guard literal capacity before mutation; computed capacities decline.
    pub(super) fn collection_append_list(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        self.guard_bounded_append(receiver, handle)?;
        let element = self.element_type(self.operand_type(receiver)?)?;
        let (value, item_rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(item_rep, element)?;
        self.push_list_element(handle, tag, value, item_rep)?;
        Ok(())
    }

    /// The ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`: the scalar's
    /// fixed-width bytes are appended straight onto the dynamic byte list by one runtime
    /// call in the authored byte order, building no encoded list first. A dynamic append
    /// never fails, so the sink's failure routing is unchanged.
    pub(super) fn collection_append_encoded_bytes(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        big: bool,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("encoded byte append arity"));
        };
        if !matches!(
            self.referent(self.operand_type(receiver)?),
            Type::Array(element)
                if matches!(resolve(self.state.input.types, *element), Type::Bits(BitsWidth::B8))
        ) {
            return Err(Decline::new(
                "encoded byte append receiver is not a list of b8",
            ));
        }
        let (bytes, float) = match self.referent(self.operand_type(item)?) {
            Type::SizedNumeric(Primitive::Int, NumericWidth::I16 | NumericWidth::U16) => (2, false),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32) => (4, false),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::U64) => (8, false),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => (4, true),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => (8, true),
            _ => return Err(Decline::new("encoded byte append value width")),
        };
        let (value, rep) = self.scalar(item)?;
        let bits = if float {
            if rep != Rep::Float {
                return Err(Decline::new("encoded byte append float representation"));
            }
            self.builder
                .ins()
                .bitcast(types::I64, MemFlagsData::new(), value)
        } else {
            if rep != Rep::Int {
                return Err(Decline::new("encoded byte append integer representation"));
            }
            value
        };
        let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
        let flags = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(big) | if float { 4 } else { 0 });
        self.call_runtime(
            &abi::LIST_APPEND_ENCODED_BYTES,
            &[handle, bits, width, flags],
        )?;
        Ok(())
    }

    /// Use declared element width for the search tag.
    pub(super) fn collection_contains_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("contains arity"));
        };
        let element = self.element_type(self.operand_type(receiver)?)?;
        let (value, item_rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(item_rep, element)?;
        let bits = self.element_bits_unpinned(value, item_rep)?;
        let found = self.call_runtime(&abi::LIST_CONTAINS, &[handle, tag, bits])?;
        self.finish_collection(destination, (found, Rep::Bool))
    }

    /// Sum elements of a numeric list using the carrier matching its element type.
    pub(super) fn collection_sum_list(
        &mut self,
        destination: Option<&MirPlace>,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let element = self.element_type(self.operand_type(receiver)?)?;
        let wide_destination =
            destination.is_some_and(|place| self.int_carriers.is_wide_slot(Self::base_slot(place)));
        let result = match rep_of(self.state.input.types, element)? {
            Rep::Int if wide_destination => {
                let unsigned = super::super::wide::is_u64_sized(self.state.input.types, element)
                    || matches!(
                        resolve(self.state.input.types, element.semantic_id()),
                        Type::ModularWord(NumericWidth::U64)
                            | Type::SaturatingWord(NumericWidth::U64)
                            | Type::RangedInt {
                                width: NumericWidth::U64,
                                ..
                            }
                            | Type::WitnessRangedInt {
                                width: NumericWidth::U64,
                                ..
                            }
                    );
                let mode = self.builder.ins().iconst(types::I32, i64::from(unsigned));
                let sum = self.runtime_wide(&abi::LIST_SUM_WIDE, &[handle, mode])?;
                if matches!(
                    resolve(self.state.input.types, element.semantic_id()),
                    Type::ModularWord(NumericWidth::U64)
                ) {
                    self.range_guard(sum)?;
                }
                (Some(sum), Rep::Int)
            }
            Rep::Int
                if super::super::wide::is_u64_sized(self.state.input.types, element)
                    || matches!(
                        resolve(self.state.input.types, element.semantic_id()),
                        Type::RangedInt {
                            width: NumericWidth::U64,
                            ..
                        } | Type::WitnessRangedInt {
                            width: NumericWidth::U64,
                            ..
                        }
                    ) =>
            {
                let total = self.call_runtime(&abi::LIST_SUM_U64, &[handle])?;
                (total, Rep::Int)
            }
            Rep::Int => (self.call_runtime(&abi::LIST_SUM_I64, &[handle])?, Rep::Int),
            Rep::Float => (
                self.call_runtime(&abi::LIST_SUM_F64, &[handle])?,
                Rep::Float,
            ),
            Rep::Dec => (self.call_runtime(&abi::LIST_SUM_DEC, &[handle])?, Rep::Dec),
            Rep::Inf => (self.call_runtime(&abi::LIST_SUM_INF, &[handle])?, Rep::Inf),
            _ => return Err(Decline::new("sum of a non-number list")),
        };
        self.finish_collection(destination, result)
    }

    /// Paired ordering requires list keys.
    pub(super) fn collection_sort_list_by_keys(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, keys] = args else {
            return Err(Decline::new("sort by keys arity"));
        };
        let keys = if self.operand_rep(keys).is_ok_and(|rep| rep == Rep::ByteRef) {
            self.byte_ref_list_handle(keys)?
        } else {
            let (keys, keys_rep) = self.scalar(keys)?;
            if keys_rep == Rep::PackedBytes {
                self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[keys])?
                    .ok_or_else(|| Decline::new("sort keys packed expansion"))?
            } else if keys_rep != Rep::List {
                return Err(Decline::new("sort keys representation"));
            } else {
                keys
            }
        };
        let sorted = self.call_runtime(&abi::LIST_SORTED_BY_KEYS, &[handle, keys])?;
        self.finish_collection(destination, (sorted, Rep::List))
    }

    /// Coerce/tag an item for copy-on-append.
    pub(super) fn collection_append_list_copy(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        self.guard_bounded_append(receiver, handle)?;
        let element = self.element_type(self.operand_type(receiver)?)?;
        let (value, item_rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(item_rep, element)?;
        let bits = self.element_bits_unpinned(value, item_rep)?;
        let appended = self.call_runtime(&abi::LIST_APPENDED, &[handle, tag, bits])?;
        self.finish_collection(destination, (appended, Rep::List))
    }

    /// Text/list slicing requires integer half-open bounds.
    pub(super) fn collection_slice_shared(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let [_, start, end] = args else {
            return Err(Decline::new("slice arity"));
        };
        let (start, start_rep) = self.scalar(start)?;
        let (end, end_rep) = self.scalar(end)?;
        if start_rep != Rep::Int || end_rep != Rep::Int {
            return Err(Decline::new("slice bound representation"));
        }
        let symbol = if rep == Rep::Text {
            &abi::TEXT_SLICE
        } else {
            &abi::LIST_SLICE
        };
        let sliced = self.call_runtime(symbol, &[handle, start, end])?;
        self.finish_collection(destination, (sliced, rep))
    }

    /// Integer count plus mode selects take/drop window.
    pub(super) fn collection_take_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, count] = args else {
            return Err(Decline::new("window arity"));
        };
        let (count, count_rep) = self.scalar(count)?;
        if count_rep != Rep::Int {
            return Err(Decline::new("window count representation"));
        }
        let mode = match op {
            MirCollectionOp::Take => 0,
            MirCollectionOp::TakeLast => 1,
            _ => 2,
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let window = self.call_runtime(&abi::LIST_WINDOW, &[handle, mode, count])?;
        self.finish_collection(destination, (window, Rep::List))
    }

    /// Optional endpoint lookup makes empty lists yield none.
    pub(super) fn collection_first_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let nonempty = self.receiver_is_nonempty_ranged_array(receiver)?;
        let index = self.list_endpoint_index(handle, op == MirCollectionOp::First)?;
        let result = if nonempty {
            let element = self.element_type(self.operand_type(receiver)?)?;
            let rep = rep_of(self.state.input.types, element)?;
            let bits = self
                .call_runtime(&abi::LIST_GET, &[handle, index])?
                .ok_or_else(|| Decline::new("list get result"))?;
            (Some(self.element_value(bits, rep)), rep)
        } else if matches!(
            resolve(
                self.state.input.types,
                self.element_type(self.operand_type(receiver)?)?
                    .semantic_id()
            ),
            Type::Primitive(Primitive::Value | Primitive::Json)
        ) {
            // An open-data cell is its own dynamic handle: boxing it again
            // changes its tag, as the indexed read already knows.
            (
                self.call_runtime(&abi::LIST_GET_OPT_FLAT, &[handle, index])?,
                Rep::Opt,
            )
        } else {
            (
                self.call_runtime(&abi::LIST_GET_OPT, &[handle, index])?,
                Rep::Opt,
            )
        };
        self.finish_collection(destination, result)
    }

    /// A ranged minimum above zero makes each successful endpoint removal nonempty; the helper
    /// that calls this intrinsic has already rejected a removal at the minimum.
    pub(super) fn collection_remove_list_end(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let nonempty_after = self.receiver_is_nonempty_ranged_array(receiver)?;
        let symbol = if op == MirCollectionOp::RemoveFirst {
            &abi::LIST_REMOVE_FIRST
        } else {
            &abi::LIST_REMOVE_LAST
        };
        let result = if nonempty_after {
            let element = self.element_type(self.operand_type(receiver)?)?;
            let rep = rep_of(self.state.input.types, element)?;
            let index = self.list_endpoint_index(handle, op == MirCollectionOp::RemoveFirst)?;
            let bits = self
                .call_runtime(&abi::LIST_GET, &[handle, index])?
                .ok_or_else(|| Decline::new("list get result"))?;
            self.call_runtime(symbol, &[handle])?;
            (Some(self.element_value(bits, rep)), rep)
        } else {
            (self.call_runtime(symbol, &[handle])?, Rep::Opt)
        };
        self.finish_collection(destination, result)
    }

    fn receiver_is_nonempty_ranged_array(&self, receiver: &MirOperand) -> Lowered<bool> {
        Ok(matches!(
            resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ),
            Type::RangedArray { min, .. } if *min > 0
        ))
    }

    fn list_endpoint_index(&mut self, handle: Value, first: bool) -> Lowered<Value> {
        if first {
            return Ok(self.builder.ins().iconst(types::I64, 0));
        }
        let length = self
            .call_runtime(&abi::LIST_LEN, &[handle])?
            .ok_or_else(|| Decline::new("length result"))?;
        let one = self.builder.ins().iconst(types::I64, 1);
        Ok(self.builder.ins().isub(length, one))
    }

    /// Reversal mutates without a result slot.
    pub(super) fn collection_reverse_list_in_place(&mut self, handle: Value) -> Lowered<()> {
        self.call_runtime(&abi::LIST_REVERSE_IN_PLACE, &[handle])?;
        Ok(())
    }

    /// Lexicographic ordering requires matching carriers.
    pub(super) fn collection_compare_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("compare arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != rep {
            return Err(Decline::new("compare operand representation"));
        }
        let ordering = self.call_runtime(&abi::LIST_COMPARE, &[handle, other])?;
        self.finish_collection(destination, (ordering, Rep::Int))
    }

    /// Argmin/argmax returns an optional index.
    pub(super) fn collection_arg_extremum_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let flag = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(op == MirCollectionOp::ArgMax));
        let index = self.call_runtime(&abi::LIST_ARG_EXTREMUM, &[handle, flag])?;
        self.finish_collection(destination, (index, Rep::Opt))
    }

    /// Request a reversed copy, not mutation.
    pub(super) fn collection_reverse_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let reversed = self.call_runtime(&abi::LIST_REVERSED, &[handle])?;
        self.finish_collection(destination, (reversed, Rep::List))
    }

    /// Request stable original indices using tagged ordering.
    pub(super) fn collection_argsort_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, direction] = args else {
            return Err(Decline::new("argsort arity"));
        };
        let (direction, rep) = self.scalar(direction)?;
        if rep != Rep::Bool {
            return Err(Decline::new("argsort direction representation"));
        }
        let indices = self.call_runtime(&abi::LIST_ARGSORT, &[handle, direction])?;
        self.finish_collection(destination, (indices, Rep::List))
    }

    /// Request a sorted copy using tagged ordering.
    pub(super) fn collection_sort_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let sorted = self.call_runtime(&abi::LIST_SORTED, &[handle])?;
        self.finish_collection(destination, (sorted, Rep::List))
    }
}

#[cfg(test)]
#[path = "direct_byte_sink_test.rs"]
mod direct_byte_sink_test;
