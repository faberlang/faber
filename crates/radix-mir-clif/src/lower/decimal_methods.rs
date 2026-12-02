//! Scalar decimal methods at the CLIF/runtime boundary.
//!
//! `lower.rs` dispatches decimal absolute value, sign, minimum, and maximum here after lowering
//! the receiver to `Rep::Dec`. Other scalar methods, arithmetic, operand adaptation, and explicit
//! decimal stores remain there; the exact handle implementation lives in `runtime/clif/src/dec.rs`.
//! Operands, type IDs, slots, and runtime imports must belong to the enclosing `FunctionLower`.
//!
//! Decimal handles hold immutable exact values, not integer payloads or floats. These methods
//! return decimal handles without rounding them into stored `d64` range. A missing destination
//! discards the result but still emits its computation. Invalid method shapes, incompatible
//! operands/destinations, and runtime import/result failures return `Decline` without rollback.
//! This file only emits CLIF and runtime calls: it does not execute decimal operations, report
//! diagnostics, write files, or launch processes. Generated runtime calls can allocate or trap.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCollectionOp, MirOperand, MirPlace,
    Rep, Value, abi, types,
};

impl FunctionLower<'_, '_> {
    /// Emit a supported scalar method on the already-lowered decimal receiver `handle`.
    ///
    /// `args` is the complete MIR argument list, including the receiver at index zero; extrema
    /// require exactly one further operand. Unary methods rely on upstream arity validation and
    /// do not inspect `args`. `destination == None` discards the computed handle; otherwise it must
    /// name a whole `Rep::Dec` slot, which `finish_collection` in `lower.rs` defines directly.
    /// Projected destinations are adapted by statement lowering before reaching this method.
    /// No decimal store-rounding operation is inserted here.
    ///
    /// # Errors
    ///
    /// Returns `Decline` for other methods, invalid extremum arity, incompatible operand/result
    /// representations, undeclared destinations, or runtime import/result failures.
    ///
    /// # Panics
    ///
    /// Panics if runtime-call emission precedes installation of the function's arena parameter.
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
            MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Sqrt) => {
                self.decimal_sqrt(handle)?
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                self.decimal_extremum(op, args, handle)?
            }
            MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Round
            | MirCollectionOp::Truncate => {
                let want_int = if let Some(place) = destination {
                    let dest_ty = self.place_type(place)?;
                    !matches!(
                        self.state.input.types.get(dest_ty.semantic_id()),
                        crate::lower::Type::Primitive(crate::lower::Primitive::Decimal)
                    ) && !matches!(
                        self.state.input.types.get(dest_ty.semantic_id()),
                        crate::lower::Type::SizedNumeric(
                            crate::lower::Primitive::Int,
                            width,
                        ) if width.is_decimal()
                    )
                } else {
                    false
                };
                if want_int {
                    let int_val = self.decimal_round_to_int(op, handle)?;
                    return self.finish_collection(destination, (Some(int_val), Rep::Int));
                }
                self.decimal_round(op, handle)?
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "decimal_scalar_method",
                    "decimal scalar method"
                ));
            }
        };
        self.finish_collection(destination, (Some(result), Rep::Dec))
    }

    /// Emit exact three-way comparison of two live decimal handles as an `i32` -1, 0, or 1.
    ///
    /// The runtime compares numeric values across scales rather than comparing handle bits.
    /// Import/result failures decline; handle validity is trusted, not dynamically checked here.
    fn decimal_order(&mut self, left: Value, right: Value) -> Lowered<Value> {
        self.call_runtime(&abi::DEC_COMPARE, &[left, right])?
            .ok_or_else(|| Decline::new("decimal comparison result"))
    }

    /// Compare a live decimal handle with a newly emitted whole-number decimal zero.
    ///
    /// Zero uses integer adaptation, not a fabricated null handle. Runtime adaptation/comparison
    /// failures decline; this helper does not convert the receiver to a stored decimal.
    fn decimal_zero_order(&mut self, handle: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let zero = self.decimal_operand(zero, Rep::Int, false)?;
        self.decimal_order(handle, zero)
    }

    /// Emit absolute value, selecting the exact negation only for a negative receiver.
    ///
    /// Both handles are computed before selection, so even a nonnegative input emits a runtime
    /// negation/allocation. No store-range check is added; runtime negation can trap on overflow.
    /// Runtime adaptation/import/result failures return `Decline` during emission.
    fn decimal_absolute(&mut self, handle: Value) -> Lowered<Value> {
        let order = self.decimal_zero_order(handle)?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, order, zero);
        let flipped = self
            .call_runtime(&abi::DEC_NEG, &[handle])?
            .ok_or_else(|| Decline::new("decimal negation result"))?;
        Ok(self.builder.ins().select(negative, flipped, handle))
    }

    /// Emit a decimal -1, 0, or 1 from the receiver's exact ordering against zero.
    ///
    /// Comparison returns whole integers, so integer-to-decimal adaptation must not interpret
    /// them as scale-8 fractional carriers. Adaptation/import/result failures return `Decline`.
    fn decimal_signum(&mut self, handle: Value) -> Lowered<Value> {
        let order = self.decimal_zero_order(handle)?;
        let sign = self.builder.ins().sextend(types::I64, order);
        // A comparison returns the whole integer -1/0/1, not a scale-8 carrier.
        self.decimal_operand(sign, Rep::Int, false)
    }

    /// Emit half-even decimal square root at the operand's own scale via the host runtime.
    fn decimal_sqrt(&mut self, handle: Value) -> Lowered<Value> {
        self.call_runtime(&abi::DEC_SQRT, &[handle])?
            .ok_or_else(|| Decline::new("decimal sqrt result"))
    }

    /// Select one of two exact decimal values for minimum or maximum, choosing `other` on ties.
    ///
    /// `op` must be minimum or maximum; the caller enforces this, since all non-minimum operations
    /// take the maximum branch here. The receiver is already lowered; only the second operand of
    /// the two-element `args` slice is read. Decimal operands retain their handles, while integer
    /// operands are interpreted as scale-8 decimal literal carriers, not whole-number conversions.
    /// Invalid arity, operand adaptation, and runtime import/result failures return `Decline`.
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
        // Strict ordering leaves equal values on the other operand, retaining that exact handle.
        let pick_receiver = self.builder.ins().icmp(cc, order, zero);
        Ok(self.builder.ins().select(pick_receiver, handle, other))
    }

    /// Round a decimal handle to an `i64` using the selected rounding mode.
    fn decimal_round_to_int(&mut self, op: MirCollectionOp, handle: Value) -> Lowered<Value> {
        let mode = match op {
            MirCollectionOp::Floor => 0,
            MirCollectionOp::Ceiling => 1,
            MirCollectionOp::Round => 2,
            MirCollectionOp::Truncate => 3,
            _ => return Err(Decline::new("non-rounding decimal op")),
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let low = self.builder.ins().iconst(types::I64, i64::MIN);
        let high = self.builder.ins().iconst(types::I64, i64::MAX);
        let integer = self
            .call_runtime(&abi::DEC_TO_INT, &[handle, mode, low, high])?
            .ok_or_else(|| Decline::new("decimal rounding integer result"))?;
        let status = self.parse_status()?;
        self.builder
            .ins()
            .trapnz(status, crate::lower::TrapCode::unwrap_user(1));
        Ok(integer)
    }

    /// Round a decimal handle to an integral decimal handle using the selected rounding mode.
    fn decimal_round(&mut self, op: MirCollectionOp, handle: Value) -> Lowered<Value> {
        let integer = self.decimal_round_to_int(op, handle)?;
        self.call_runtime(&abi::DEC_INT, &[integer])?
            .ok_or_else(|| Decline::new("decimal rounding result"))
    }
}

#[cfg(test)]
#[path = "decimal_methods_test.rs"]
mod tests;
