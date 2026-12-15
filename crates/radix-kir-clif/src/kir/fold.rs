//! Serial folds: one lane reduces a whole domain in the defined order.
//!
//! A fold of scope [`FoldScope::Serial`] runs on the lane that reaches it, so
//! nothing cooperates and nothing synchronizes. A [`FoldScope::Subgroup`] fold
//! is the same fold: the target's subgroup is one lane. The lowering is the order's
//! definition, written as native code:
//!
//! * **`Sum` and `Product`** over `f32` or `f64`: element `i` joins partial
//!   `i mod P`, which starts at the operation's identity and combines its
//!   elements in ascending order; the partials then combine in the halving
//!   tree `part[p] = part[p] op part[p + step]` for `step = P/2 .. 1`. The `P`
//!   partials live in a stack slot of the lane's frame, so a row's bits are
//!   the bits any other realization of the same order gives. Each combine is
//!   one rounded float operation; Cranelift never contracts it.
//! * **`All` and `Any`** over booleans: one conjunction or disjunction accumulator,
//!   initialized to true or false respectively.
//! * **`ArgMax` and `ArgMin`**: the same law over the elements' coordinates: the winner's
//!   index, the lowest on a tie.
//! * **`Max` and `Min`**: the ordered combine law is a total order (a number
//!   beats NaN, ties go to the first index), so its result does not depend on
//!   the order the elements meet. One accumulator walks the domain ascending
//!   and a later element replaces it only when it outranks it strictly. The
//!   partial count is not observable and costs nothing here.
//!
//! A fold with grid-stage data is the lower stage of a whole-grid fold and folds its own domain
//! in the plain order. Everything else is refused by name: a fold of a wider scope than the
//! subgroup, unsupported operand types, more than [`MAX_PARTIALS`] partials,
//! and unsupported operations.

use super::expressions::Overflow;
use super::lane::{Lane, Local};
use super::values::{Val, is_integer, is_u64};
use super::{internal, not_yet};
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
        // The target's subgroup is one lane (width 1), so the subgroup a lane folds with is the
        // lane alone: a subgroup fold is the serial fold of the same order.
        if !matches!(fold.scope, FoldScope::Serial | FoldScope::Subgroup) {
            return Err(not_yet(format!(
                "a {} scope fold (only serial and subgroup folds)",
                fold.scope.name()
            )));
        }
        // A fold that carries grid-stage data is the lower stage of a whole-grid fold: it folds
        // its own domain, the slot's elements, in the plain defined order. The slots and their
        // combine are the program's other stages, so the data does not change this statement.
        // A hardware-ordered fold on CPU (`subgroup_width == 1`) folds in one
        // ascending pass, matching the oracle.
        let partials = match &fold.order {
            FoldOrder::Defined { partials, .. } => *partials,
            FoldOrder::Target => 1,
        };
        if partials > MAX_PARTIALS {
            return Err(not_yet(format!(
                "a fold of {partials} partials (at most {MAX_PARTIALS})"
            )));
        }
        let float_carrier = |ty: ScalarType| match ty {
            ScalarType::F32 => Ok(types::F32),
            ScalarType::F64 => Ok(types::F64),
            _ => Err(not_yet("a fold over a type that is not f32 or f64")),
        };
        let result = match fold.op {
            FoldOp::Sum | FoldOp::Product if is_integer(fold.ty) => {
                self.int_algebraic_fold(fold)?
            }
            FoldOp::Sum | FoldOp::Product => {
                self.algebraic_fold(fold, partials, float_carrier(fold.ty)?)?
            }
            FoldOp::All | FoldOp::Any if fold.ty == ScalarType::Bool => self.boolean_fold(fold)?,
            FoldOp::Mean => {
                let carrier = float_carrier(fold.ty)?;
                let sum = self.algebraic_fold(fold, partials, carrier)?;
                let count = self.size(&fold.domain.count)?;
                let count_f = self.b.ins().fcvt_from_uint(carrier, count);
                self.b.ins().fdiv(sum, count_f)
            }
            FoldOp::Max | FoldOp::Min if is_integer(fold.ty) => self.int_extremum_fold(fold)?,
            FoldOp::Max | FoldOp::Min => self.extremum_fold(fold, float_carrier(fold.ty)?)?,
            // The result is the winner's coordinate, an unsigned index; the elements are floats or integers.
            FoldOp::ArgMax | FoldOp::ArgMin => {
                if !matches!(
                    fold.ty,
                    ScalarType::U32 | ScalarType::U64 | ScalarType::I32 | ScalarType::I64
                ) {
                    return Err(internal("an arg fold that does not give an integer index"));
                }
                let element = self.peek_scalar(&fold.domain.elem).ok_or_else(|| {
                    not_yet("an arg fold element of a type the printer cannot read")
                })?;
                if is_integer(element) {
                    self.int_arg_fold(fold, element)?
                } else {
                    self.arg_fold(fold, float_carrier(element)?)?
                }
            }
            other => return Err(not_yet(format!("a serial {} fold", other.name()))),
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
        let expected = if matches!(fold.op, FoldOp::ArgMax | FoldOp::ArgMin) {
            // An arg fold's type is its result's: its elements are the numbers it ranks.
            element
                .scalar_type()
                .filter(|ty| matches!(ty, ScalarType::F32 | ScalarType::F64) || is_integer(*ty))
        } else if is_integer(fold.ty) {
            // Integer elements of any width widen to exact i64 in the ether.
            element.scalar_type().filter(|ty| is_integer(*ty))
        } else {
            Some(fold.ty)
        };
        if element.scalar_type().is_none() || element.scalar_type() != expected {
            return Err(internal("a fold whose elements are not of the fold's type"));
        }
        body(self, counter, element.one());
        let one = self.b.ins().iconst(types::I64, 1);
        let next = self.b.ins().iadd(counter, one);
        self.b.ins().jump(head, &[BlockArg::Value(next)]);
        self.b.switch_to_block(exit);
        Ok(())
    }

    /// Short-circuiting boolean conjunction or disjunction with empty-domain identity.
    ///
    /// An empty domain returns the identity immediately (`true` for `All`, `false`
    /// for `Any`). Otherwise each element is tested in ascending index order and the
    /// loop exits immediately on the first decisive value (`false` for `All`, `true`
    /// for `Any`).
    fn boolean_fold(&mut self, fold: &Fold) -> Result<Value, PrintError> {
        let all = fold.op == FoldOp::All;
        let count = self.size(&fold.domain.count)?;
        let head = self.b.create_block();
        let enter = self.b.create_block();
        let step = self.b.create_block();
        let exit = self.b.create_block();
        self.b.append_block_param(head, types::I64);
        self.b.append_block_param(exit, types::I8);
        let first = self.b.ins().iconst(types::I64, 0);
        self.b.ins().jump(head, &[BlockArg::Value(first)]);

        self.b.switch_to_block(head);
        let counter = self.b.block_params(head)[0];
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, counter, count);
        let identity = self.b.ins().iconst(types::I8, i64::from(all));
        self.b
            .ins()
            .brif(more, enter, &[], exit, &[BlockArg::Value(identity)]);

        self.b.switch_to_block(enter);
        self.locals.insert(
            fold.domain.index,
            Local::Value(Val::int(ScalarType::U32, counter)),
        );
        let element = self.expr(&fold.domain.elem)?;
        if element.scalar_type() != Some(ScalarType::Bool) {
            return Err(internal("a boolean fold whose elements are not bool"));
        }
        let elem = element.one();
        if all {
            let zero = self.b.ins().iconst(types::I8, 0);
            self.b
                .ins()
                .brif(elem, step, &[], exit, &[BlockArg::Value(zero)]);
        } else {
            let one = self.b.ins().iconst(types::I8, 1);
            self.b
                .ins()
                .brif(elem, exit, &[BlockArg::Value(one)], step, &[]);
        }

        self.b.switch_to_block(step);
        let one = self.b.ins().iconst(types::I64, 1);
        let next = self.b.ins().iadd(counter, one);
        self.b.ins().jump(head, &[BlockArg::Value(next)]);

        self.b.switch_to_block(exit);
        Ok(self.b.block_params(exit)[0])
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

    /// The scalar type an element expression gives, read from the places and conversions it is
    /// made of before it is lowered (a loop-carried accumulator needs its carrier first).
    fn peek_scalar(&self, expr: &radix_kir::ir::Expr) -> Option<ScalarType> {
        use radix_kir::ir::Expr;
        match expr {
            Expr::Load { from, .. } => {
                let row = match from {
                    radix_kir::ir::Place::Buffer { param, .. } => self.buffers.get(param),
                    radix_kir::ir::Place::Scratch { name, .. } => self.scratch.get(name),
                    radix_kir::ir::Place::Private { array, .. } => self.private.get(array),
                    _ => None,
                }?;
                match row.cell {
                    super::lane::Cell::Scalar(ScalarType::F16 | ScalarType::Bf16) => {
                        Some(ScalarType::F32)
                    }
                    super::lane::Cell::Scalar(scalar) => Some(scalar),
                    super::lane::Cell::Aggregate(_) => None,
                }
            }
            Expr::Select { then, .. } => self.peek_scalar(then),
            Expr::Convert { to, .. } => Some(*to),
            Expr::Var(var) => match self.locals.get(var)? {
                Local::Value(val) => val.scalar_type(),
                Local::Var { ty, .. } => match ty {
                    radix_kir::types::Type::Scalar(scalar) => Some(*scalar),
                    _ => None,
                },
            },
            _ => None,
        }
    }

    /// `ArgMax` or `ArgMin` under the ordered combine law: the coordinate of the winner. One
    /// accumulator walks the domain ascending and a later element replaces it only when it
    /// outranks it strictly (a number beats NaN, a tie keeps the earlier coordinate); a domain of
    /// nothing but NaN gives coordinate zero.
    fn arg_fold(&mut self, fold: &Fold, carrier: types::Type) -> Result<Value, PrintError> {
        let best = self.b.declare_var(carrier);
        let best_at = self.b.declare_var(types::I64);
        let seen = self.b.declare_var(types::I8);
        let zero = self.float_constant(carrier, 0.0);
        let first = self.b.ins().iconst(types::I64, 0);
        let unseen = self.b.ins().iconst(types::I8, 0);
        self.b.def_var(best, zero);
        self.b.def_var(best_at, first);
        self.b.def_var(seen, unseen);
        let better = if fold.op == FoldOp::ArgMax {
            FloatCC::GreaterThan
        } else {
            FloatCC::LessThan
        };
        self.each_element(fold, |lane, counter, element| {
            let held = lane.b.use_var(best);
            let held_at = lane.b.use_var(best_at);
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
            let chosen_at = lane.b.ins().select(take, counter, held_at);
            lane.b.def_var(best, chosen);
            lane.b.def_var(best_at, chosen_at);
            let now_seen = lane.b.ins().iconst(types::I8, 1);
            lane.b.def_var(seen, now_seen);
        })?;
        Ok(self.b.use_var(best_at))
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

    /// Integer `Sum` or `Product`: exact and associative, so one checked
    /// accumulator walks the domain ascending.
    fn int_algebraic_fold(&mut self, fold: &Fold) -> Result<Value, PrintError> {
        let product = fold.op == FoldOp::Product;
        let unsigned = is_u64(fold.ty);
        let acc = self.b.declare_var(types::I64);
        let init = self.b.ins().iconst(types::I64, i64::from(product));
        self.b.def_var(acc, init);
        self.each_element(fold, |lane, _counter, element| {
            let cur = lane.b.use_var(acc);
            let next = if unsigned {
                let (val, overflow) = if product {
                    lane.b.ins().umul_overflow(cur, element)
                } else {
                    lane.b.ins().uadd_overflow(cur, element)
                };
                lane.fatal_if(overflow, lane.fatal_arith);
                val
            } else {
                let op = if product {
                    Overflow::Mul
                } else {
                    Overflow::Add
                };
                lane.checked(op, cur, element)
            };
            lane.b.def_var(acc, next);
        })?;
        Ok(self.b.use_var(acc))
    }

    /// Integer `Max` or `Min` with one accumulator.
    fn int_extremum_fold(&mut self, fold: &Fold) -> Result<Value, PrintError> {
        let best = self.b.declare_var(types::I64);
        let seen = self.b.declare_var(types::I8);
        let zero = self.b.ins().iconst(types::I64, 0);
        let unseen = self.b.ins().iconst(types::I8, 0);
        self.b.def_var(best, zero);
        self.b.def_var(seen, unseen);
        let better = match (fold.op, is_u64(fold.ty)) {
            (FoldOp::Max, true) => IntCC::UnsignedGreaterThan,
            (FoldOp::Max, false) => IntCC::SignedGreaterThan,
            (_, true) => IntCC::UnsignedLessThan,
            (_, false) => IntCC::SignedLessThan,
        };
        self.each_element(fold, |lane, _counter, element| {
            let held = lane.b.use_var(best);
            let was_seen = lane.b.use_var(seen);
            let unset = lane.b.ins().bxor_imm_s(was_seen, 1);
            let beats = lane.b.ins().icmp(better, element, held);
            let take = lane.b.ins().bor(unset, beats);
            let chosen = lane.b.ins().select(take, element, held);
            lane.b.def_var(best, chosen);
            let now_seen = lane.b.ins().iconst(types::I8, 1);
            lane.b.def_var(seen, now_seen);
        })?;
        Ok(self.b.use_var(best))
    }

    /// Integer `ArgMax` or `ArgMin`: ties keep the earliest index.
    fn int_arg_fold(&mut self, fold: &Fold, elem_ty: ScalarType) -> Result<Value, PrintError> {
        let best = self.b.declare_var(types::I64);
        let best_at = self.b.declare_var(types::I64);
        let seen = self.b.declare_var(types::I8);
        let zero = self.b.ins().iconst(types::I64, 0);
        let unseen = self.b.ins().iconst(types::I8, 0);
        self.b.def_var(best, zero);
        self.b.def_var(best_at, zero);
        self.b.def_var(seen, unseen);
        let better = match (fold.op, is_u64(elem_ty)) {
            (FoldOp::ArgMax, true) => IntCC::UnsignedGreaterThan,
            (FoldOp::ArgMax, false) => IntCC::SignedGreaterThan,
            (_, true) => IntCC::UnsignedLessThan,
            (_, false) => IntCC::SignedLessThan,
        };
        self.each_element(fold, |lane, counter, element| {
            let held = lane.b.use_var(best);
            let held_at = lane.b.use_var(best_at);
            let was_seen = lane.b.use_var(seen);
            let unset = lane.b.ins().bxor_imm_s(was_seen, 1);
            let beats = lane.b.ins().icmp(better, element, held);
            let take = lane.b.ins().bor(unset, beats);
            let chosen = lane.b.ins().select(take, element, held);
            let chosen_at = lane.b.ins().select(take, counter, held_at);
            lane.b.def_var(best, chosen);
            lane.b.def_var(best_at, chosen_at);
            let now_seen = lane.b.ins().iconst(types::I8, 1);
            lane.b.def_var(seen, now_seen);
        })?;
        Ok(self.b.use_var(best_at))
    }
}
