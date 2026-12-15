//! Operations on non-owning byte-list carriers.

use crate::lower::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCollectionOp, MirOperand, MirPlace,
    Rep, Value, abi, types,
};

impl FunctionLower<'_, '_> {
    pub(in crate::lower) fn byte_ref_list_handle(
        &mut self,
        operand: &MirOperand,
    ) -> Lowered<Value> {
        let (kind, handle) = self.byte_ref_operand(operand)?;
        let not_list = self.builder.ins().icmp_imm_s(IntCC::NotEqual, kind, 0);
        self.trap_if(not_list, "byte-list carrier requires list backing")?;
        Ok(handle)
    }

    pub(super) fn collection_byte_ref(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let receiver = args
            .first()
            .ok_or_else(|| Decline::new("byte-list carrier arity"))?;
        let (kind, handle) = self.byte_ref_operand(receiver)?;
        let result = match op {
            MirCollectionOp::TopK => return self.collection_topk(destination, args, kind, handle),
            MirCollectionOp::ByteViewChecked => {
                return self.collection_byte_view_checked_with_kind(
                    destination,
                    args,
                    kind,
                    handle,
                );
            }
            MirCollectionOp::Length | MirCollectionOp::IsEmpty => {
                let length = self
                    .call_runtime(&abi::BYTE_LIST_LEN, &[kind, handle])?
                    .ok_or_else(|| Decline::new("byte-list carrier length"))?;
                if op == MirCollectionOp::IsEmpty {
                    (
                        Some(self.builder.ins().icmp_imm_s(IntCC::Equal, length, 0)),
                        Rep::Bool,
                    )
                } else {
                    (Some(length), Rep::Int)
                }
            }
            MirCollectionOp::Index => {
                let [_, index] = args else {
                    return Err(Decline::new("byte-list carrier index arity"));
                };
                let (value, rep) = self.scalar(index)?;
                if rep == Rep::Tuple {
                    return Err(Decline::new("byte-list carrier range index"));
                }
                let index = self.integer_index_for_operand(index, value, rep)?;
                let destination = destination
                    .ok_or_else(|| Decline::new("byte-list carrier index destination"))?;
                let result_rep =
                    super::super::rep_of(self.state.input.types, self.place_type(destination)?)?;
                if result_rep == Rep::Opt {
                    (
                        self.call_runtime(&abi::BYTE_LIST_GET_OPT, &[kind, handle, index])?,
                        Rep::Opt,
                    )
                } else if result_rep == Rep::Bits(super::super::BitsWidth::B8) {
                    (
                        self.call_runtime(&abi::BYTE_LIST_GET, &[kind, handle, index])?,
                        result_rep,
                    )
                } else {
                    return Err(Decline::new(
                        "byte-list carrier index result representation",
                    ));
                }
            }
            MirCollectionOp::Contains | MirCollectionOp::AppendImmutable => {
                let [_, item] = args else {
                    return Err(Decline::new("byte-list carrier item arity"));
                };
                let element = self.element_type(self.operand_type(receiver)?)?;
                let (item, rep) = self.element_operand(item, element)?;
                if rep != Rep::Bits(super::super::BitsWidth::B8) {
                    return Err(Decline::new("byte-list carrier item representation"));
                }
                let symbol = if op == MirCollectionOp::Contains {
                    &abi::BYTE_LIST_CONTAINS
                } else {
                    &abi::BYTE_LIST_APPENDED
                };
                (
                    self.call_runtime(symbol, &[kind, handle, item])?,
                    if op == MirCollectionOp::Contains {
                        Rep::Bool
                    } else {
                        Rep::List
                    },
                )
            }
            MirCollectionOp::Compare => {
                let [_, other] = args else {
                    return Err(Decline::new("byte-list carrier compare arity"));
                };
                let (other_kind, other_handle) = self.byte_ref_operand(other)?;
                (
                    self.call_runtime(
                        &abi::BYTE_LIST_COMPARE,
                        &[kind, handle, other_kind, other_handle],
                    )?,
                    Rep::Int,
                )
            }
            MirCollectionOp::Reverse | MirCollectionOp::Sort => {
                let symbol = if op == MirCollectionOp::Reverse {
                    &abi::BYTE_LIST_REVERSED
                } else {
                    &abi::BYTE_LIST_SORTED
                };
                (self.call_runtime(symbol, &[kind, handle])?, Rep::List)
            }
            MirCollectionOp::Slice => {
                let [_, start, end] = args else {
                    return Err(Decline::new("byte-list carrier slice arity"));
                };
                let (start, start_rep) = self.scalar(start)?;
                let (end, end_rep) = self.scalar(end)?;
                if start_rep != Rep::Int || end_rep != Rep::Int {
                    return Err(Decline::new("byte-list carrier slice bound"));
                }
                (
                    self.call_runtime(&abi::BYTE_LIST_SLICE, &[kind, handle, start, end])?,
                    Rep::List,
                )
            }
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst => {
                let [_, count] = args else {
                    return Err(Decline::new("byte-list carrier window arity"));
                };
                let (count, rep) = self.scalar(count)?;
                if rep != Rep::Int {
                    return Err(Decline::new("byte-list carrier window count"));
                }
                let length = self
                    .call_runtime(&abi::BYTE_LIST_LEN, &[kind, handle])?
                    .ok_or_else(|| Decline::new("byte-list carrier length"))?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
                let count = self.builder.ins().select(negative, zero, count);
                let too_large = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, count, length);
                let count = self.builder.ins().select(too_large, length, count);
                let (start, end) = match op {
                    MirCollectionOp::Take => (zero, count),
                    MirCollectionOp::TakeLast => (self.builder.ins().isub(length, count), length),
                    _ => (count, length),
                };
                (
                    self.call_runtime(&abi::BYTE_LIST_SLICE, &[kind, handle, start, end])?,
                    Rep::List,
                )
            }
            MirCollectionOp::Sum
            | MirCollectionOp::Minimum
            | MirCollectionOp::Maximum
            | MirCollectionOp::ArgMin
            | MirCollectionOp::ArgMax
            | MirCollectionOp::SortByKeys
            | MirCollectionOp::Argsort
            | MirCollectionOp::First
            | MirCollectionOp::Last => {
                let handle = self.byte_ref_list_handle(receiver)?;
                return self.collection_list(destination, op, args, receiver, handle, Rep::List);
            }
            _ => {
                return Err(Decline::new(format!(
                    "byte-list carrier collection operation {op:?}"
                )));
            }
        };
        self.finish_collection(destination, result)
    }
}
