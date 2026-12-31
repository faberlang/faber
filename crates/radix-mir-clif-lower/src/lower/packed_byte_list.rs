//! Inline and runtime lowering for the 1 B/byte [`Rep::PackedBytes`] carrier.
//!
//! Field displacements are read directly from [`FaberClifPackedByteListHeader`] so
//! hot push, length, indexed read, and indexed write paths stay aligned with the
//! runtime contract on 64-bit hosts without duplicating magic offsets.

use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirCollectionOp, MirOperand, MirPlace,
};
use radix_types::{BitsWidth, NumericWidth, Primitive, Type};

use crate::abi;
use crate::lower::{
    BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, Rep, Value,
    rep_of, resolve, types,
};

impl FunctionLower<'_, '_> {
    /// Construct a fresh packed byte list (empty, literal elements, or spreads) into `destination`.
    pub(in crate::lower) fn construct_packed_byte_list(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let element = self.element_type(aggregate.ty)?;
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("packed byte list fields"));
        };
        let list = if !items.is_empty()
            && items
                .iter()
                .all(|item| matches!(item, MirAggregateItem::Operand(_)))
        {
            let count = i64::try_from(items.len()).unwrap_or(0);
            let cap = self.builder.ins().iconst(types::I64, count);
            self.call_runtime(&abi::PACKED_BYTE_LIST_WITH_CAPACITY, &[cap])?
                .ok_or_else(|| Decline::new("packed byte list with_capacity result"))?
        } else {
            self.call_runtime(&abi::PACKED_BYTE_LIST_NEW, &[])?
                .ok_or_else(|| Decline::new("packed byte list new result"))?
        };
        for item in items {
            match item {
                MirAggregateItem::Operand(operand) => {
                    let (value, _) = self.element_operand(operand, element)?;
                    let byte = self.builder.ins().ireduce(types::I8, value);
                    self.inline_packed_byte_list_push(list, byte)?;
                }
                MirAggregateItem::Spread(operand) => {
                    let (source, rep) = self.scalar(operand)?;
                    match rep {
                        Rep::PackedBytes => {
                            self.call_runtime(&abi::PACKED_BYTE_LIST_EXTEND, &[list, source])?;
                        }
                        Rep::List => {
                            let packed = self
                                .call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[source])?
                                .ok_or_else(|| Decline::new("packed byte list spread convert"))?;
                            self.call_runtime(&abi::PACKED_BYTE_LIST_EXTEND, &[list, packed])?;
                        }
                        Rep::ByteRef => {
                            let (kind, handle) = self.byte_ref_operand(operand)?;
                            self.call_runtime(
                                &abi::PACKED_BYTE_LIST_EXTEND_CARRIER,
                                &[list, kind, handle],
                            )?;
                        }
                        _ => return Err(Decline::new("spread of a non-list into packed bytes")),
                    }
                }
            }
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::PackedBytes {
            return Err(Decline::new("packed byte list destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Lower every collection operation on a [`Rep::PackedBytes`] receiver.
    pub(in crate::lower) fn collection_packed_byte_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        match op {
            MirCollectionOp::Length => {
                let len = self.inline_packed_byte_list_len(handle)?;
                self.finish_collection(destination, (Some(len), Rep::Int))
            }
            MirCollectionOp::IsEmpty => {
                let len = self.inline_packed_byte_list_len(handle)?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let empty = self.builder.ins().icmp(IntCC::Equal, len, zero);
                self.finish_collection(destination, (Some(empty), Rep::Bool))
            }
            MirCollectionOp::Append => {
                let [_, item] = args else {
                    return Err(Decline::new("packed byte list append arity"));
                };
                self.guard_bounded_append(receiver, handle)?;
                let element = self.element_type(self.operand_type(receiver)?)?;
                let (value, _) = self.element_operand(item, element)?;
                let byte = self.builder.ins().ireduce(types::I8, value);
                self.inline_packed_byte_list_push(handle, byte)
            }
            MirCollectionOp::AppendImmutable => {
                let [_, item] = args else {
                    return Err(Decline::new("packed byte list append immutable arity"));
                };
                self.guard_bounded_append(receiver, handle)?;
                let element = self.element_type(self.operand_type(receiver)?)?;
                let (value, _) = self.element_operand(item, element)?;
                let byte = self.builder.ins().ireduce(types::I8, value);
                let appended =
                    self.call_runtime(&abi::PACKED_BYTE_LIST_APPEND_IMMUTABLE, &[handle, byte])?;
                self.finish_collection(destination, (appended, Rep::PackedBytes))
            }
            MirCollectionOp::AppendEncodedBytes { big } => {
                self.collection_append_encoded_packed_bytes(args, receiver, handle, big)
            }
            MirCollectionOp::Index => {
                self.collection_index_packed_byte_list(destination, args, handle)
            }
            MirCollectionOp::ByteViewChecked => self.collection_byte_view_checked(
                destination,
                args,
                abi::BYTE_LIST_CARRIER_PACKED,
                handle,
            ),
            MirCollectionOp::Contains => {
                let [_, item] = args else {
                    return Err(Decline::new("packed byte list contains arity"));
                };
                let element = self.element_type(self.operand_type(receiver)?)?;
                let (value, _) = self.element_operand(item, element)?;
                let found = self.call_runtime(&abi::PACKED_BYTE_LIST_CONTAINS, &[handle, value])?;
                self.finish_collection(destination, (found, Rep::Bool))
            }
            MirCollectionOp::Slice => {
                let [_, start, end] = args else {
                    return Err(Decline::new("packed byte list slice arity"));
                };
                let (start, start_rep) = self.scalar(start)?;
                let (end, end_rep) = self.scalar(end)?;
                if start_rep != Rep::Int || end_rep != Rep::Int {
                    return Err(Decline::new("slice bound representation"));
                }
                let sliced =
                    self.call_runtime(&abi::PACKED_BYTE_LIST_SLICE, &[handle, start, end])?;
                self.finish_collection(destination, (sliced, Rep::PackedBytes))
            }
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst => {
                let [_, count] = args else {
                    return Err(Decline::new("packed byte list window arity"));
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
                let window =
                    self.call_runtime(&abi::PACKED_BYTE_LIST_WINDOW, &[handle, mode, count])?;
                self.finish_collection(destination, (window, Rep::PackedBytes))
            }
            MirCollectionOp::First | MirCollectionOp::Last => {
                self.collection_first_packed_byte_list(destination, op, receiver, handle)
            }
            MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast => {
                self.collection_remove_packed_byte_list_end(destination, op, receiver, handle)
            }
            MirCollectionOp::ReverseInPlace => {
                self.call_runtime(&abi::PACKED_BYTE_LIST_REVERSE_IN_PLACE, &[handle])?;
                Ok(())
            }
            MirCollectionOp::Reverse => {
                let reversed = self.call_runtime(&abi::PACKED_BYTE_LIST_REVERSED, &[handle])?;
                self.finish_collection(destination, (reversed, Rep::PackedBytes))
            }
            MirCollectionOp::Sort => {
                let sorted = self.call_runtime(&abi::PACKED_BYTE_LIST_SORTED, &[handle])?;
                self.finish_collection(destination, (sorted, Rep::PackedBytes))
            }
            MirCollectionOp::Compare => {
                let [_, other] = args else {
                    return Err(Decline::new("packed byte list compare arity"));
                };
                let (other, other_rep) = self.scalar(other)?;
                if other_rep != Rep::PackedBytes {
                    return Err(Decline::new("compare operand representation"));
                }
                let ordering =
                    self.call_runtime(&abi::PACKED_BYTE_LIST_COMPARE, &[handle, other])?;
                self.finish_collection(destination, (ordering, Rep::Int))
            }
            MirCollectionOp::TopK => {
                let kind = self
                    .builder
                    .ins()
                    .iconst(types::I64, abi::BYTE_LIST_CARRIER_PACKED);
                self.collection_topk(destination, args, kind, handle)
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                let [_, bound] = args else {
                    return Err(Decline::new("list extremum arity"));
                };
                let (bound, _) = self.scalar(bound)?;
                let mode = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(op == MirCollectionOp::Maximum));
                let expanded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[handle])?
                    .ok_or_else(|| Decline::new("packed byte list expansion"))?;
                let result = self
                    .call_runtime(&abi::LIST_EXTREMUM, &[expanded, bound, mode])?
                    .ok_or_else(|| Decline::new("packed byte list extremum result"))?;
                let packed = self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[result])?;
                self.finish_collection(destination, (packed, Rep::PackedBytes))
            }
            MirCollectionOp::SortByKeys => {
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
                let expanded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[handle])?
                    .ok_or_else(|| Decline::new("packed byte list expansion"))?;
                let sorted = self
                    .call_runtime(&abi::LIST_SORTED_BY_KEYS, &[expanded, keys])?
                    .ok_or_else(|| Decline::new("packed byte list sort_by_keys result"))?;
                let packed = self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[sorted])?;
                self.finish_collection(destination, (packed, Rep::PackedBytes))
            }
            MirCollectionOp::Sum
            | MirCollectionOp::ArgMax
            | MirCollectionOp::ArgMin
            | MirCollectionOp::Argsort
            | MirCollectionOp::Join => {
                let expanded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[handle])?
                    .ok_or_else(|| Decline::new("packed byte list expansion"))?;
                self.collection_list(destination, op, args, receiver, expanded, Rep::List)
            }
            _ => Err(crate::lower::decline_not_yet!(
                "collection_operation_on",
                format!("collection operation {op:?} on PackedBytes")
            )),
        }
    }

    fn collection_index_packed_byte_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, index] = args else {
            return Err(Decline::new("packed byte list index arity"));
        };
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep == Rep::Tuple {
            let window = self
                .call_runtime(&abi::PACKED_BYTE_LIST_RANGE, &[handle, index_val])?
                .ok_or_else(|| Decline::new("packed byte list window result"))?;
            let Some(destination) = destination else {
                return Ok(());
            };
            return self.define_result(destination, Some(window), Rep::PackedBytes);
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        let Some(destination) = destination else {
            return Err(Decline::new("packed byte list index without destination"));
        };
        let element_rep = rep_of(self.state.input.types, self.place_type(destination)?)?;
        let result = if element_rep == Rep::Opt {
            let found = self
                .call_runtime(&abi::PACKED_BYTE_LIST_GET_OPT, &[handle, index])?
                .ok_or_else(|| Decline::new("packed byte list get_opt result"))?;
            (Some(found), Rep::Opt)
        } else {
            let byte = self.inline_packed_byte_list_get(handle, index)?;
            (Some(byte), Rep::Bits(BitsWidth::B8))
        };
        self.finish_collection(Some(destination), result)
    }

    fn collection_append_encoded_packed_bytes(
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
            &abi::PACKED_BYTE_LIST_APPEND_ENCODED_BYTES,
            &[handle, bits, width, flags],
        )?;
        Ok(())
    }

    fn collection_first_packed_byte_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let nonempty = matches!(
            resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ),
            Type::RangedArray { min, .. } if *min > 0
        );
        let index = if op == MirCollectionOp::First {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            let len = self.inline_packed_byte_list_len(handle)?;
            let one = self.builder.ins().iconst(types::I64, 1);
            self.builder.ins().isub(len, one)
        };
        let result = if nonempty {
            let byte = self.inline_packed_byte_list_get(handle, index)?;
            (Some(byte), Rep::Bits(BitsWidth::B8))
        } else {
            (
                self.call_runtime(&abi::PACKED_BYTE_LIST_GET_OPT, &[handle, index])?,
                Rep::Opt,
            )
        };
        self.finish_collection(destination, result)
    }

    fn collection_remove_packed_byte_list_end(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let nonempty_after = matches!(
            resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ),
            Type::RangedArray { min, .. } if *min > 0
        );
        let symbol = if op == MirCollectionOp::RemoveFirst {
            &abi::PACKED_BYTE_LIST_REMOVE_FIRST
        } else {
            &abi::PACKED_BYTE_LIST_REMOVE_LAST
        };
        let result = if nonempty_after {
            let index = if op == MirCollectionOp::RemoveFirst {
                self.builder.ins().iconst(types::I64, 0)
            } else {
                let len = self.inline_packed_byte_list_len(handle)?;
                let one = self.builder.ins().iconst(types::I64, 1);
                self.builder.ins().isub(len, one)
            };
            let byte = self.inline_packed_byte_list_get(handle, index)?;
            self.call_runtime(symbol, &[handle])?;
            (Some(byte), Rep::Bits(BitsWidth::B8))
        } else {
            (self.call_runtime(symbol, &[handle])?, Rep::Opt)
        };
        self.finish_collection(destination, result)
    }

    /// Read `len` inline from [`FaberClifPackedByteListHeader`] on 64-bit hosts.
    pub(in crate::lower) fn inline_packed_byte_list_len(&mut self, list: Value) -> Lowered<Value> {
        let Some((_, len_disp, _)) = self.packed_byte_list_displacements() else {
            return self
                .call_runtime(&abi::PACKED_BYTE_LIST_LEN, &[list])?
                .ok_or_else(|| Decline::new("packed byte list len result"));
        };
        Ok(self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, len_disp))
    }

    /// Push one `i8` byte inline when `length < capacity`; call runtime only on cold growth.
    pub(in crate::lower) fn inline_packed_byte_list_push(
        &mut self,
        list: Value,
        byte: Value,
    ) -> Lowered<()> {
        let Some((items_disp, len_disp, cap_disp)) = self.packed_byte_list_displacements() else {
            self.call_runtime(&abi::PACKED_BYTE_LIST_PUSH, &[list, byte])?;
            return Ok(());
        };
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, len_disp);
        let cap = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, cap_disp);
        let has_room = self.builder.ins().icmp(IntCC::UnsignedLessThan, len, cap);

        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder.ins().brif(has_room, fast, &[], slow, &[]);

        self.builder.switch_to_block(fast);
        let items = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, items_disp);
        let addr = self.builder.ins().iadd(items, len);
        self.builder.ins().store(MemFlagsData::new(), byte, addr, 0);
        let next = self.builder.ins().iadd_imm_s(len, 1);
        self.builder
            .ins()
            .store(MemFlagsData::new(), next, list, len_disp);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(slow);
        self.call_runtime(&abi::PACKED_BYTE_LIST_PUSH, &[list, byte])?;
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        Ok(())
    }

    /// Load one byte zero-extended to `i64`, branching to the cold runtime trap helper on OOB.
    pub(in crate::lower) fn inline_packed_byte_list_get(
        &mut self,
        list: Value,
        index: Value,
    ) -> Lowered<Value> {
        let Some((_, len_disp, _)) = self.packed_byte_list_displacements() else {
            return self
                .call_runtime(&abi::PACKED_BYTE_LIST_GET, &[list, index])?
                .ok_or_else(|| Decline::new("packed byte list get result"));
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
        let byte = self.inline_packed_byte_list_get_unchecked(list, index)?;
        self.builder.ins().jump(done, &[BlockArg::Value(byte)]);

        self.builder.switch_to_block(miss);
        let byte = self
            .call_runtime(&abi::PACKED_BYTE_LIST_GET, &[list, index])?
            .ok_or_else(|| Decline::new("packed byte list get result"))?;
        self.builder.ins().jump(done, &[BlockArg::Value(byte)]);

        self.builder.switch_to_block(done);
        Ok(self.builder.block_params(done)[0])
    }

    /// Load one byte zero-extended to `i64` for a MIR-proven in-bounds index.
    pub(in crate::lower) fn inline_packed_byte_list_get_unchecked(
        &mut self,
        list: Value,
        index: Value,
    ) -> Lowered<Value> {
        let Some((items_disp, _, _)) = self.packed_byte_list_displacements() else {
            return self
                .call_runtime(&abi::PACKED_BYTE_LIST_GET, &[list, index])?
                .ok_or_else(|| Decline::new("packed byte list get result"));
        };
        let items = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, items_disp);
        let addr = self.builder.ins().iadd(items, index);
        Ok(self
            .builder
            .ins()
            .uload8(types::I64, MemFlagsData::new(), addr, 0))
    }

    /// Overwrite one `i8` byte inline, branching to the cold runtime trap helper on OOB.
    pub(in crate::lower) fn inline_packed_byte_list_set(
        &mut self,
        list: Value,
        index: Value,
        byte: Value,
    ) -> Lowered<()> {
        let Some((_, len_disp, _)) = self.packed_byte_list_displacements() else {
            self.call_runtime(&abi::PACKED_BYTE_LIST_SET, &[list, index, byte])?;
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
        self.inline_packed_byte_list_set_unchecked(list, index, byte)?;
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(miss);
        self.call_runtime(&abi::PACKED_BYTE_LIST_SET, &[list, index, byte])?;
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        Ok(())
    }

    /// Overwrite one `i8` byte directly for a MIR-proven in-bounds index.
    pub(in crate::lower) fn inline_packed_byte_list_set_unchecked(
        &mut self,
        list: Value,
        index: Value,
        byte: Value,
    ) -> Lowered<()> {
        let Some((items_disp, _, _)) = self.packed_byte_list_displacements() else {
            self.call_runtime(&abi::PACKED_BYTE_LIST_SET, &[list, index, byte])?;
            return Ok(());
        };
        let items = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, items_disp);
        let addr = self.builder.ins().iadd(items, index);
        self.builder.ins().store(MemFlagsData::new(), byte, addr, 0);
        Ok(())
    }
}
