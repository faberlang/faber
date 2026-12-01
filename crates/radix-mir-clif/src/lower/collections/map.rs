//! Map, ledger, and set collection-operation lowering.

use crate::abi;
use crate::lower::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCollectionOp, MirOperand, MirPlace,
    MirType, Primitive, Rep, Type, Value, rep_of, resolve, types,
};

impl FunctionLower<'_, '_> {
    /// Use the common map/set entry count ABI.
    pub(super) fn collection_length_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let length = self.call_runtime(&abi::MAP_LEN, &[handle])?;
        self.finish_collection(destination, (length, Rep::Int))
    }

    /// Map/set emptiness shares the count ABI.
    pub(super) fn collection_is_empty_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let length = self
            .call_runtime(&abi::MAP_LEN, &[handle])?
            .ok_or_else(|| Decline::new("length result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let empty = self.builder.ins().icmp(IntCC::Equal, length, zero);
        self.finish_collection(destination, (Some(empty), Rep::Bool))
    }

    /// Destination optionality selects lookup ABI.
    pub(super) fn collection_index_map(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, key] = args else {
            return Err(Decline::new("index arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("index without destination"));
        };
        let (key_ty, value_ty) = self.map_types(self.operand_type(receiver)?)?;
        let (key, key_rep) = self.element_operand(key, key_ty)?;
        let key_tag = self.cell_tag_value(key_rep, key_ty)?;
        let key = self.element_bits(key, key_rep);
        let result_rep = rep_of(self.state.input.types, self.place_type(destination)?)?;
        let open_values = matches!(
            resolve(self.state.input.types, value_ty.semantic_id()),
            Type::Primitive(Primitive::Value | Primitive::Json)
        );
        let result = if result_rep == Rep::Opt {
            // An open-data map hands its stored box back; any other optional wraps the entry.
            let symbol = if open_values {
                &abi::MAP_GET_OPEN
            } else {
                &abi::MAP_GET_OPT
            };
            (
                self.call_runtime(symbol, &[handle, key_tag, key])?,
                Rep::Opt,
            )
        } else {
            let bits = self
                .call_runtime(&abi::MAP_GET, &[handle, key_tag, key])?
                .ok_or_else(|| Decline::new("map get result"))?;
            (Some(self.element_value(bits, result_rep)), result_rep)
        };
        self.finish_collection(Some(destination), result)
    }

    /// Membership/deletion share tagged keys and boolean results.
    pub(super) fn collection_contains_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, key] = args else {
            return Err(Decline::new("key arity"));
        };
        let key_ty = match resolve(
            self.state.input.types,
            self.operand_type(receiver)?.semantic_id(),
        ) {
            Type::Map(key, _) | Type::Ledger(key, _) | Type::Set(key) => MirType::semantic(*key),
            _ => return Err(Decline::new("key access of a non-map")),
        };
        let (key, key_rep) = self.element_operand(key, key_ty)?;
        let key_tag = self.cell_tag_value(key_rep, key_ty)?;
        let key = self.element_bits(key, key_rep);
        let symbol = if op == MirCollectionOp::Delete {
            &abi::MAP_REMOVE
        } else {
            &abi::MAP_HAS
        };
        let found = self.call_runtime(symbol, &[handle, key_tag, key])?;
        self.finish_collection(destination, (found, Rep::Bool))
    }

    /// Coerce/tag keys and values independently.
    pub(super) fn collection_put_map(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, key, value] = args else {
            return Err(Decline::new("put arity"));
        };
        let (key_ty, value_ty) = self.map_types(self.operand_type(receiver)?)?;
        let (key, key_rep) = self.element_operand(key, key_ty)?;
        let (value, value_rep) = self.element_operand(value, value_ty)?;
        let key_tag = self.cell_tag_value(key_rep, key_ty)?;
        let key = self.element_bits(key, key_rep);
        let value_tag = self.cell_tag_value(value_rep, value_ty)?;
        let value = self.element_bits(value, value_rep);
        self.call_runtime(&abi::MAP_SET, &[handle, key_tag, key, value_tag, value])?;
        Ok(())
    }

    /// Store a tagged key with unused zero value.
    pub(super) fn collection_append_set(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        let element = match resolve(
            self.state.input.types,
            self.operand_type(receiver)?.semantic_id(),
        ) {
            Type::Set(element) => MirType::semantic(*element),
            _ => return Err(crate::lower::decline_not_yet!("set_type", "set type")),
        };
        let (value, rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(rep, element)?;
        let bits = self.element_bits(value, rep);
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.call_runtime(&abi::MAP_SET, &[handle, tag, bits, zero_tag, zero])?;
        Ok(())
    }

    /// Return keys retaining stored tags.
    pub(super) fn collection_keys_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let keys = self.call_runtime(&abi::MAP_KEYS, &[handle])?;
        self.finish_collection(destination, (keys, Rep::List))
    }

    /// Return values retaining stored tags.
    pub(super) fn collection_values_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let values = self.call_runtime(&abi::MAP_VALUES, &[handle])?;
        self.finish_collection(destination, (values, Rep::List))
    }

    /// Set algebra requires another set operand.
    pub(super) fn collection_set_algebra(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("set algebra arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != Rep::Set {
            return Err(Decline::new("set algebra operand"));
        }
        let code = match op {
            MirCollectionOp::Union => 0,
            MirCollectionOp::Intersection => 1,
            MirCollectionOp::Difference => 2,
            _ => 3,
        };
        let code = self.builder.ins().iconst(types::I32, code);
        let set = self.call_runtime(&abi::SET_ALGEBRA, &[handle, other, code])?;
        self.finish_collection(destination, (set, Rep::Set))
    }

    /// Subset/superset testing requires another set.
    pub(super) fn collection_set_relation(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("set algebra arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != Rep::Set {
            return Err(Decline::new("set algebra operand"));
        }
        let mode = match op {
            MirCollectionOp::IsSubset => 0,
            MirCollectionOp::IsSuperset => 1,
            MirCollectionOp::IsStrictSubset => 2,
            MirCollectionOp::IsStrictSuperset => 3,
            _ => return Err(Decline::new("set relation op")),
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let relation = self.call_runtime(&abi::SET_SUBSET, &[handle, other, mode])?;
        self.finish_collection(destination, (relation, Rep::Bool))
    }
}
