//! Serial folds: one lane reduces a whole domain in the defined order.
//!
//! A fold of scope [`FoldScope::Serial`] runs on the lane that reaches it, so
//! nothing cooperates and nothing synchronizes. The lowering is the order's
//! definition, written as native code:
//!
//! * **`Sum` and `Product`** over `f32` or `f64`: element `i` joins partial
//!   `i mod P`, which starts at the operation's identity and combines its
//!   elements in ascending order; the partials then combine in the halving
//!   tree `part[p] = part[p] op part[p + step]` for `step = P/2 .. 1`. The `P`
//!   partials live in a stack slot of the lane's frame, so a row's bits are
//!   the bits any other realization of the same order gives. Each combine is
//!   one rounded float operation; Cranelift never contracts it.
//! * **`Max` and `Min`**: the ordered combine law is a total order (a number
//!   beats NaN, ties go to the first index), so its result does not depend on
//!   the order the elements meet. One accumulator walks the domain ascending
//!   and a later element replaces it only when it outranks it strictly. The
//!   partial count is not observable and costs nothing here.
//!
//! Everything else is refused by name: a fold of a wider scope, a grid stage,
//! a hardware-ordered fold, a type that is not `f32` or `f64`, more than
//! [`MAX_PARTIALS`] partials, and an operation other than the four above.

use super::lane::{Lane, Local};
use super::unsupported;
use super::values::Val;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    BlockArg, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Value, types,
};
use radix_kir::fold::{Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::printer::PrintError;
use radix_kir::types::ScalarType;

/// The most partials a serial fold unrolls into its frame.
const MAX_PARTIALS: u32 = 1024;

impl Lane<'_, '_> {
    /// Lower a serial fold and bind its result.
    pub fn fold(&mut self, fold: &Fold) -> Result<(), PrintError> {
        if fold.scope != FoldScope::Serial {
            return Err(unsupported(format!(
                "a {} scope fold (only serial folds)",
                fold.scope.name()
            )));
        }
        let partials = match &fold.order {
            FoldOrder::Defined {
                partials,
                grid: None,
                ..
            } => *partials,
            FoldOrder::Defined { grid: Some(_), .. } => {
                return Err(unsupported("a fold grid stage"));
            }
            FoldOrder::Target => return Err(unsupported("a hardware-ordered fold")),
        };
        if partials > MAX_PARTIALS {
            return Err(unsupported(format!(
                "a fold of {partials} partials (at most {MAX_PARTIALS})"
            )));
        }
        let carrier = match fold.ty {
            ScalarType::F32 => types::F32,
            ScalarType::F64 => types::F64,
            _ => return Err(unsupported("a fold over a type that is not f32 or f64")),
        };
        let result = match fold.op {
            FoldOp::Sum | FoldOp::Product => self.algebraic_fold(fold, partials, carrier)?,
            FoldOp::Max | FoldOp::Min => self.extremum_fold(fold, carrier)?,
            other => return Err(unsupported(format!("a serial {} fold", other.name()))),
        };
        self.locals
            .insert(fold.result, Local::Value(Val::scalar(fold.ty, result)));
        Ok(())
    }

    /// Run `body` once per element, in ascending index order: the element's
    /// index (a 64-bit counter) and its value. The domain's index variable is
    /// bound to the counter as a `u32`.
    fn each_element(
        &mut self,
        fold: &Fold,
        mut body: impl FnMut(&mut Self, Value, Value),
    ) -> Result<(), PrintError> {
        let count = self.size(&fold.domain.count)?;
        let head = self.b.create_block();
        let enter = self.b.create_block();
        let exit = self.b.create_block();
        self.b.append_block_param(head, types::I64);
        let first = self.b.ins().iconst(types::I64, 0);
        self.b.ins().jump(head, &[BlockArg::Value(first)]);
        self.b.switch_to_block(head);
        let counter = self.b.block_params(head)[0];
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, counter, count);
        self.b.ins().brif(more, enter, &[], exit, &[]);
        self.b.switch_to_block(enter);
        self.locals.insert(
            fold.domain.index,
            Local::Value(Val::int(ScalarType::U32, counter)),
        );
        let element = self.expr(&fold.domain.elem)?;
        if element.scalar_type() != Some(fold.ty) {
            return Err(unsupported(
                "a fold whose elements are not of the fold's type",
            ));
        }
        body(self, counter, element.one());
        let one = self.b.ins().iconst(types::I64, 1);
        let next = self.b.ins().iadd(counter, one);
        self.b.ins().jump(head, &[BlockArg::Value(next)]);
        self.b.switch_to_block(exit);
        Ok(())
    }

    /// `Sum` or `Product` in the defined order, over `partials` partials.
    fn algebraic_fold(
        &mut self,
        fold: &Fold,
        partials: u32,
        carrier: types::Type,
    ) -> Result<Value, PrintError> {
        let product = fold.op == FoldOp::Product;
        let width = carrier.bytes();
        let shift = u8::try_from(width.trailing_zeros()).unwrap_or(0);
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            partials * width,
            shift,
        ));
        let frame = self.b.ins().stack_addr(self.pointer, slot, 0);
        let flags = MemFlagsData::new();
        let offset = |part: u32| i32::try_from(part * width).unwrap_or(i32::MAX);
        let identity = self.float_constant(carrier, if product { 1.0 } else { 0.0 });
        for part in 0..partials {
            self.b.ins().store(flags, identity, frame, offset(part));
        }
        let mask = i64::from(partials - 1);
        self.each_element(fold, |lane, counter, element| {
            let mask = lane.b.ins().iconst(types::I64, mask);
            let part = lane.b.ins().band(counter, mask);
            let shift = lane.b.ins().iconst(types::I64, i64::from(shift));
            let byte = lane.b.ins().ishl(part, shift);
            let at = lane.b.ins().iadd(frame, byte);
            let held = lane.b.ins().load(carrier, flags, at, 0);
            let joined = lane.combine(product, held, element);
            lane.b.ins().store(flags, joined, at, 0);
        })?;
        let mut step = partials / 2;
        while step >= 1 {
            for part in 0..step {
                let low = self.b.ins().load(carrier, flags, frame, offset(part));
                let high = self
                    .b
                    .ins()
                    .load(carrier, flags, frame, offset(part + step));
                let joined = self.combine(product, low, high);
                self.b.ins().store(flags, joined, frame, offset(part));
            }
            step /= 2;
        }
        Ok(self.b.ins().load(carrier, flags, frame, 0))
    }

    fn combine(&mut self, product: bool, a: Value, b: Value) -> Value {
        if product {
            self.b.ins().fmul(a, b)
        } else {
            self.b.ins().fadd(a, b)
        }
    }

    fn float_constant(&mut self, carrier: types::Type, value: f64) -> Value {
        if carrier == types::F32 {
            #[allow(clippy::cast_possible_truncation, reason = "0.0 and 1.0 are exact")]
            self.b.ins().f32const(value as f32)
        } else {
            self.b.ins().f64const(value)
        }
    }

    /// `Max` or `Min` under the ordered combine law, with one accumulator.
    ///
    /// A later element replaces the accumulator when nothing has been seen,
    /// when the accumulator is NaN and the element is a number, or when the
    /// element is strictly better; a tie keeps the earlier index.
    fn extremum_fold(&mut self, fold: &Fold, carrier: types::Type) -> Result<Value, PrintError> {
        let best = self.b.declare_var(carrier);
        let seen = self.b.declare_var(types::I8);
        let zero = self.float_constant(carrier, 0.0);
        let unseen = self.b.ins().iconst(types::I8, 0);
        self.b.def_var(best, zero);
        self.b.def_var(seen, unseen);
        let better = if fold.op == FoldOp::Max {
            FloatCC::GreaterThan
        } else {
            FloatCC::LessThan
        };
        self.each_element(fold, |lane, _counter, element| {
            let held = lane.b.use_var(best);
            let was_seen = lane.b.use_var(seen);
            let unset = lane.b.ins().bxor_imm_s(was_seen, 1);
            let held_nan = lane.b.ins().fcmp(FloatCC::Unordered, held, held);
            let element_nan = lane.b.ins().fcmp(FloatCC::Unordered, element, element);
            let element_number = lane.b.ins().bxor_imm_s(element_nan, 1);
            let rescues = lane.b.ins().band(held_nan, element_number);
            let beats = lane.b.ins().fcmp(better, element, held);
            let take = lane.b.ins().bor(unset, rescues);
            let take = lane.b.ins().bor(take, beats);
            let chosen = lane.b.ins().select(take, element, held);
            lane.b.def_var(best, chosen);
            let now_seen = lane.b.ins().iconst(types::I8, 1);
            lane.b.def_var(seen, now_seen);
        })?;
        Ok(self.b.use_var(best))
    }
}
