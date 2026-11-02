//! Scalar decimal methods at the CLIF/runtime boundary.
//!
//! Decimal values are immutable exact handles, not integer payloads or floats.
//! Selecting a value preserves its scale; only an explicit MIR store rounds it.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCollectionOp, MirOperand, MirPlace,
    Rep, Value, abi, types,
};

impl FunctionLower<'_, '_> {
    pub(super) fn collection_decimal(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = match op {
            MirCollectionOp::Absolute => self.decimal_absolute(handle)?,
            MirCollectionOp::Signum => self.decimal_signum(handle)?,
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                self.decimal_extremum(op, args, handle)?
            }
            _ => return Err(Decline::new("decimal scalar method")),
        };
        self.finish_collection(destination, (Some(result), Rep::Dec))
    }

    fn decimal_order(&mut self, left: Value, right: Value) -> Lowered<Value> {
        self.call_runtime(&abi::DEC_COMPARE, &[left, right])?
            .ok_or_else(|| Decline::new("decimal comparison result"))
    }

    fn decimal_zero_order(&mut self, handle: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let zero = self.decimal_operand(zero, Rep::Int, false)?;
        self.decimal_order(handle, zero)
    }

    fn decimal_absolute(&mut self, handle: Value) -> Lowered<Value> {
        let order = self.decimal_zero_order(handle)?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, order, zero);
        let flipped = self
            .call_runtime(&abi::DEC_NEG, &[handle])?
            .ok_or_else(|| Decline::new("decimal negation result"))?;
        Ok(self.builder.ins().select(negative, flipped, handle))
    }

    fn decimal_signum(&mut self, handle: Value) -> Lowered<Value> {
        let order = self.decimal_zero_order(handle)?;
        let sign = self.builder.ins().sextend(types::I64, order);
        // A comparison returns the whole integer -1/0/1, not a scale-8 carrier.
        self.decimal_operand(sign, Rep::Int, false)
    }

    fn decimal_extremum(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<Value> {
        let [_, other] = args else {
            return Err(Decline::new("decimal extremum arity"));
        };
        let (other, rep) = self.scalar(other)?;
        // Untyped decimal literals arrive as scale-8 integer carriers in MIR.
        let other = self.decimal_operand(other, rep, true)?;
        let order = self.decimal_order(handle, other)?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let cc = if op == MirCollectionOp::Minimum {
            IntCC::SignedLessThan
        } else {
            IntCC::SignedGreaterThan
        };
        let pick_receiver = self.builder.ins().icmp(cc, order, zero);
        Ok(self.builder.ins().select(pick_receiver, handle, other))
    }
}
