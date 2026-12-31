//! Interval clamp, query, combine, and materialization lowering.

use crate::abi;
use crate::lower::conversion_payload::label;
use crate::lower::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCollectionOp, MirOperand, MirPlace,
    MirType, Rep, Type, TypeId, Value, convert, packed_tensor_kind_code, rep_of, resolve,
    trap_text, types,
};

impl FunctionLower<'_, '_> {
    /// Integer clamp uses interval query mode.
    pub(super) fn collection_clamp_int(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, target] = args else {
            return Err(Decline::new("interval clamp arity"));
        };
        let (target, target_rep) = self.scalar(target)?;
        if target_rep != Rep::Tuple {
            return Err(Decline::new("interval clamp representation"));
        }
        let mode = self.builder.ins().iconst(types::I32, 2);
        let clamped = self.call_runtime(&abi::INTERVAL_QUERY, &[mode, target, handle])?;
        self.finish_collection(destination, (clamped, Rep::Int))
    }

    /// Empty intersection traps rather than returning none.
    pub(super) fn collection_interval_clamp(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("interval clamp arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != Rep::Tuple {
            return Err(Decline::new("interval clamp representation"));
        }
        let mode = self.builder.ins().iconst(types::I32, 2);
        let boxed = self
            .call_runtime(&abi::INTERVAL_COMBINE, &[mode, handle, other])?
            .ok_or_else(|| Decline::new("interval clamp result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let empty = self.builder.ins().icmp(IntCC::Equal, boxed, zero);
        self.trap_if(empty, trap_text::INTERVAL_CLAMP_EMPTY)?;
        let bits = self.call_runtime(&abi::OPT_BITS, &[boxed])?;
        self.finish_collection(destination, (bits, Rep::Tuple))
    }

    /// Normalize runtime containment results to `i8` booleans.
    pub(super) fn collection_query_interval(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let (mode, value) = if op == MirCollectionOp::IntervalLength {
            (0, self.builder.ins().iconst(types::I64, 0))
        } else {
            let [_, value] = args else {
                return Err(Decline::new("interval query arity"));
            };
            let (value, value_rep) = self.scalar(value)?;
            if value_rep != Rep::Int {
                return Err(Decline::new("interval query representation"));
            }
            let mode = if op == MirCollectionOp::IntervalContains {
                1
            } else {
                2
            };
            (mode, value)
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let answer = self
            .call_runtime(&abi::INTERVAL_QUERY, &[mode, handle, value])?
            .ok_or_else(|| Decline::new("interval query result"))?;
        let result = if op == MirCollectionOp::IntervalContains {
            let zero = self.builder.ins().iconst(types::I64, 0);
            (
                Some(self.builder.ins().icmp(IntCC::NotEqual, answer, zero)),
                Rep::Bool,
            )
        } else {
            (Some(answer), Rep::Int)
        };
        self.finish_collection(destination, result)
    }

    /// Return optional intersection/union handles.
    pub(super) fn collection_combine_intervals(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("interval combine arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != Rep::Tuple {
            return Err(Decline::new("interval combine representation"));
        }
        let mode = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(op == MirCollectionOp::IntervalUnion));
        let combined = self.call_runtime(&abi::INTERVAL_COMBINE, &[mode, handle, other])?;
        self.finish_collection(destination, (combined, Rep::Opt))
    }

    /// Point-set inclusion relation (`⊆`, `⊇`, `⊂`, `⊃`) between two unit-step integer intervals.
    pub(super) fn collection_interval_relation(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("interval relation arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != Rep::Tuple {
            return Err(Decline::new("interval relation representation"));
        }
        let unsigned = self.operand_interval_bound_is_u64(receiver)?;
        let base_mode = match op {
            MirCollectionOp::IsSubset => 0,
            MirCollectionOp::IsSuperset => 1,
            MirCollectionOp::IsStrictSubset => 2,
            MirCollectionOp::IsStrictSuperset => 3,
            _ => return Err(Decline::new("interval relation op")),
        };
        let mode = self
            .builder
            .ins()
            .iconst(types::I32, base_mode + if unsigned { 4 } else { 0 });
        let relation = self.call_runtime(&abi::INTERVAL_RELATION, &[mode, handle, other])?;
        self.finish_collection(destination, (relation, Rep::Bool))
    }

    fn operand_interval_bound_is_u64(&self, operand: &MirOperand) -> Lowered<bool> {
        let ty = self.operand_type(operand)?;
        let Type::Range(bound, _) = resolve(self.state.input.types, ty.semantic_id()) else {
            return Ok(false);
        };
        Ok(matches!(
            resolve(self.state.input.types, *bound),
            Type::Primitive(radix_types::Primitive::Unsigned)
                | Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::U64)
                | Type::ModularWord(radix_types::NumericWidth::U64)
                | Type::SaturatingWord(radix_types::NumericWidth::U64)
                | Type::RangedInt {
                    width: radix_types::NumericWidth::U64,
                    ..
                }
                | Type::WitnessRangedInt {
                    width: radix_types::NumericWidth::U64,
                    ..
                }
        ))
    }

    /// Require a list or device-enabled tensor destination if present.
    pub(super) fn collection_materialize_interval(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = if let Some(destination) = destination {
            let ty = self.place_type(destination)?;
            match resolve(self.state.input.types, ty.semantic_id()) {
                Type::Tensor(element, _) => {
                    let element = *element;
                    self.materialize_interval_to_tensor(handle, ty, element)?
                }
                _ if rep_of(self.state.input.types, ty)? != Rep::List => {
                    return Err(crate::lower::decline_not_yet!(
                        "interval_materialized_as_a_non_list",
                        "interval materialized as a non-list"
                    ));
                }
                _ => (
                    self.call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?,
                    Rep::List,
                ),
            }
        } else {
            (
                self.call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?,
                Rep::List,
            )
        };
        self.finish_collection(destination, result)
    }

    fn materialize_interval_to_tensor(
        &mut self,
        handle: Value,
        ty: MirType,
        element: TypeId,
    ) -> Lowered<(Option<Value>, Rep)> {
        if self.state.input.device.is_none() {
            return Err(crate::lower::decline_not_yet!(
                "interval_materialized_as_a_non_list",
                "interval materialized as a non-list"
            ));
        }
        let list = self
            .call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?
            .ok_or_else(|| Decline::new("interval materialize list result"))?;
        let extents = self.tensor_extents(ty, None, "interval materialize tensor")?;
        if packed_tensor_kind_code(self.state.input.types, element).is_some() {
            return Err(crate::lower::decline_not_yet!(
                "element",
                "interval materialize tensor element"
            ));
        }
        let kind = self.flat_kind(element, "interval materialize tensor")?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero_bits = self.builder.ins().iconst(types::I64, 0);
        let exact = self.builder.ins().iconst(types::I32, 0);
        let tensor = self
            .call_runtime(
                &abi::device::TENSOR_FROM_FLAT,
                &[list, extents, kind, zero_tag, zero_bits, exact],
            )?
            .ok_or_else(|| Decline::new("interval materialize tensor result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, tensor, zero);
        let tensor = self.finish_conversion(
            tensor,
            Some((
                failed,
                convert::Failure::Call(&abi::device::TENSOR_FLAT_FAILURE, label::LIST, "tensor"),
            )),
            None,
            Rep::Tensor,
            None,
        )?;
        Ok((Some(tensor), Rep::Tensor))
    }
}
