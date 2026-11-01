//! Exact integer intermediates: the wide-carrier half of integer lowering.
//!
//! An integer expression is a number, not a slot: it computes the exact
//! mathematical value, and every operand and intermediate must lie in
//! `[-2^63, 2^64 - 1]`; a value outside that range traps (the numeric model
//! in `docs/design/numeric-model.md`). A local and every ordinary temporary
//! hold an `i64`, so an expression whose static type is the cap (`int`,
//! `i64`, `u64`) — where an intermediate can leave the `i64` carrier while
//! staying exact — computes in an `i128` carrier instead: `a + 1` with `a`
//! the largest `int` is a value the next operation can still use, and only
//! the store into a bounded slot decides whether it fits.
//!
//! The carrier is a property of the Cranelift value, not of [`Rep`]: a value
//! of CLIF type `I128` is a wide integer. Reading an operand for a consumer
//! that needs an `i64` ([`FunctionLower::scalar`]) narrows it with a range
//! check; arithmetic, comparison, display and the implicit store read it
//! wide ([`FunctionLower::scalar_wide`]). A temporary that only integer
//! arithmetic (or a copy of one such temporary) defines is declared `I128`
//! ([`wide_temps`]); every other slot stays `I64`.
//!
//! This module owns the wide operations, the exact-range guard and the
//! runtime hand-offs; the store policies that finally admit a value into a
//! typed slot, and the checked `i64` operations below the cap, live in the
//! parent `lower` module, and the callee side of every runtime symbol lives
//! in `runtime/clif`. Failure is a [`Decline`] naming the unsupported shape;
//! a range violation is always a trap, never a wrapped or clamped value.
//!
//! Multiplication of two operands known to come from `i64` is one `imul`;
//! any other product and every wide division go through the runtime,
//! because Cranelift lowers neither an `i128` overflow check nor `i128`
//! division.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirFunction, MirOperand,
    MirPlace, MirPlaceBase, MirStatementKind, MirTempId, MirTerminatorKind, MirType, MirUnOp,
    MirValueKind, NumericWidth, Primitive, Rep, RuntimeSymbol, Type, TypeTable, Value, abi, rep_of,
    resolve, trap_text, types,
};

/// The lowest exact integer: the exact range is the union of the `i64` and
/// `u64` ranges, so its ends are `i64::MIN` and `u64::MAX`.
const EXACT_MIN: i128 = i64::MIN as i128;
/// The highest exact integer (see [`EXACT_MIN`]).
const EXACT_MAX: i128 = u64::MAX as i128;

/// Whether `ty` is the cap of the integer range: unsized `int`, or the sized
/// `i64`/`u64`. An expression of such a type computes in the wide carrier,
/// because its intermediates can leave `i64` while staying exact
/// (`i64::MAX + 1`, a `u64` literal at the top of the range); a narrower
/// width takes the checked `i64` operations of the parent module unless an
/// operand is already wide. Aliases are resolved first, so a type alias to
/// the cap counts.
pub(super) fn cap_int(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        resolve(table, ty.semantic_id()),
        Type::Primitive(Primitive::Numerus)
            | Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64 | NumericWidth::U64)
    )
}

/// Whether `op` is an integer operation that produces a number: the
/// arithmetic and bit operations, not the comparisons (those produce a
/// `bool` and go through [`FunctionLower::wide_compare`]). `wide_temps`
/// uses this to decide which temporaries the wide carrier owns, and the
/// parent module's integer dispatch uses it to route an operation to
/// `wide_arithmetic`.
pub(super) fn arithmetic(op: MirBinOp) -> bool {
    matches!(
        op,
        MirBinOp::Add
            | MirBinOp::Sub
            | MirBinOp::Mul
            | MirBinOp::Div
            | MirBinOp::Mod
            | MirBinOp::BitAnd
            | MirBinOp::BitOr
            | MirBinOp::BitXor
            | MirBinOp::Shl
            | MirBinOp::Shr
    )
}

/// The temporaries that only integer arithmetic — or a copy of one such
/// temporary — defines: they hold an `i128`.
///
/// A temporary is a candidate when its declared type is the cap with the
/// integer representation, and it stops being one when any statement defines
/// it any other way: through a place projection, a call, a runtime call, a
/// construct, or either exit of a `try` call. Because a copy chains through
/// another temporary, removing one candidate can invalidate the arithmetic
/// shape of a later copy, so removals iterate to a fixpoint. Locals are
/// never wide: parameters and cross-statement storage stay in the `i64`
/// carrier, and the store path narrows into them.
pub(super) fn wide_temps(
    table: &TypeTable,
    function: &MirFunction,
) -> handroll::FxHashSet<MirTempId> {
    use handroll::FxHashSet;
    let mut candidates: FxHashSet<MirTempId> = function
        .temps
        .iter()
        .filter(|temp| cap_int(table, temp.ty) && rep_of(table, temp.ty) == Ok(Rep::Int))
        .map(|temp| temp.id)
        .collect();
    // A candidate keeps the wide carrier only while every definition of it
    // is arithmetic or a copy of another candidate.
    let temp_of = |place: &MirPlace| match place.base {
        MirPlaceBase::Temp(id) => Some(id),
        MirPlaceBase::Local(_) => None,
    };
    // Only a temporary can hold the wide carrier; a local never does.
    loop {
        let mut removed = Vec::new();
        for block in &function.blocks {
            for statement in &block.statements {
                match &statement.kind {
                    MirStatementKind::Assign { place, value } => {
                        let Some(id) = temp_of(place) else { continue };
                        let arithmetic = place.projections.is_empty()
                            && match &value.kind {
                                MirValueKind::Binary { op, .. } => arithmetic(*op),
                                MirValueKind::Unary { op, .. } => {
                                    // Negation and bit-not compute exact
                                    // values too, so a temporary they define
                                    // is still arithmetic-only.
                                    matches!(op, MirUnOp::Neg | MirUnOp::BitNot)
                                }
                                // A copy of another candidate keeps the chain.
                                MirValueKind::Operand(MirOperand::Temp(source)) => {
                                    candidates.contains(source)
                                }
                                MirValueKind::Operand(MirOperand::Place(source)) => {
                                    source.projections.is_empty()
                                        && temp_of(source).is_some_and(|s| candidates.contains(&s))
                                }
                                _ => false,
                            };
                        if !arithmetic {
                            removed.push(id);
                        }
                    }
                    MirStatementKind::Call { destination, .. }
                    | MirStatementKind::RuntimeCall { destination, .. } => {
                        removed.extend(destination.as_ref().and_then(temp_of));
                    }
                    MirStatementKind::Construct { destination, .. } => {
                        removed.extend(temp_of(destination));
                    }
                }
            }
            if let MirTerminatorKind::TryCall {
                destination,
                error_place,
                ..
            } = &block.terminator.kind
            {
                removed.extend(destination.as_ref().and_then(temp_of));
                removed.extend(temp_of(error_place));
            }
        }
        // Removing one candidate can break a later copy that read it, so
        // repeat until a round removes nothing.
        let before = candidates.len();
        for id in removed {
            candidates.remove(&id);
        }
        if candidates.len() == before {
            return candidates;
        }
    }
}

impl FunctionLower<'_, '_> {
    /// Whether `value` carries a wide integer. The carrier is a fact of the
    /// Cranelift value — its DFG type is `I128` — and the MIR type is never
    /// consulted.
    pub(super) fn is_wide(&self, value: Value) -> bool {
        self.builder.func.dfg.value_type(value) == types::I128
    }

    /// An `i64` value as the wide carrier; a wide value stays itself. Every
    /// sign-extension is recorded in the `narrow` set, so a later operation
    /// can tell this wide value is mathematically an `i64` (the single
    /// `imul` path of `wide_arithmetic` relies on that).
    pub(super) fn widen(&mut self, value: Value) -> Value {
        if self.is_wide(value) {
            return value;
        }
        let wide = self.builder.ins().sextend(types::I128, value);
        self.narrow.insert(wide);
        wide
    }

    /// An exact integer constant in the wide carrier: `iconst` has no
    /// `i128` form, so the constant is built as two `i64` halves joined by
    /// `iconcat`.
    pub(super) fn wide_const(&mut self, value: i128) -> Value {
        let bytes = value.to_le_bytes();
        let low = i64::from_le_bytes(std::array::from_fn(|index| bytes[index]));
        let low = self.builder.ins().iconst(types::I64, low);
        let high = self.builder.ins().iconst(types::I64, (value >> 64) as i64);
        self.builder.ins().iconcat(low, high)
    }

    /// Zero in the wide carrier: the initial value of every wide slot, so
    /// that each variable is defined on every path.
    pub(super) fn wide_zero(&mut self) -> Value {
        self.wide_const(0)
    }

    /// Traps with the shared overflow wording (the runner's) unless the wide
    /// value lies in the exact range; this guard is what makes every wide
    /// result a legal exact integer.
    fn range_guard(&mut self, value: Value) -> Lowered<()> {
        let low = self.wide_const(EXACT_MIN);
        let high = self.wide_const(EXACT_MAX);
        let below = self.builder.ins().icmp(IntCC::SignedLessThan, value, low);
        let above = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, value, high);
        let outside = self.builder.ins().bor(below, above);
        self.trap_if(outside, trap_text::NUMERUS_OVERFLOW)
    }

    /// A wide value as the `i64` carrier, trapping when it does not fit; an
    /// `i64` value stays itself. A wide constant known to be beyond `i64`
    /// (the `huge` set: a `u64` literal at or above `2^63`) is declined
    /// instead — the trap could never pass, so the shape is named at
    /// lowering time rather than compiled into an always-failing check.
    pub(super) fn narrow(&mut self, value: Value) -> Lowered<Value> {
        if !self.is_wide(value) {
            return Ok(value);
        }
        if self.huge.contains(&value) {
            return Err(Decline::new("integer constant beyond i64"));
        }
        // The value fits exactly when re-extending the low half reproduces it.
        let low = self.builder.ins().ireduce(types::I64, value);
        let back = self.builder.ins().sextend(types::I128, low);
        let differs = self.builder.ins().icmp(IntCC::NotEqual, back, value);
        self.trap_if(differs, trap_text::NUMERUS_OVERFLOW)?;
        Ok(low)
    }

    /// An integer value in the carrier its destination slot holds: widened
    /// into a wide slot, narrowed (with the range trap) into an `i64` slot.
    /// The store is where an exact intermediate first meets a bounded slot,
    /// so this is the seam between the two carriers.
    pub(super) fn fit_int(&mut self, value: Value, wide: bool) -> Lowered<Value> {
        if wide {
            Ok(self.widen(value))
        } else {
            self.narrow(value)
        }
    }

    /// The two halves of a wide value, low then high: the form the wide
    /// runtime symbols take their arguments and results in.
    pub(super) fn split_wide(&mut self, value: Value) -> (Value, Value) {
        self.builder.ins().isplit(value)
    }

    /// Call a two-half runtime symbol and rebuild its wide result: the C ABI
    /// carries only the low half back, so the high half is fetched from
    /// `WIDE_HI`, which holds the half of the latest wide result. The two
    /// calls are adjacent because any other wide call in between would
    /// replace that half.
    fn runtime_wide(&mut self, symbol: &RuntimeSymbol, args: &[Value]) -> Lowered<Value> {
        let low = self
            .call_runtime(symbol, args)?
            .ok_or_else(|| Decline::new("wide arithmetic result"))?;
        let high = self
            .call_runtime(&abi::WIDE_HI, &[])?
            .ok_or_else(|| Decline::new("wide arithmetic result"))?;
        Ok(self.builder.ins().iconcat(low, high))
    }

    /// One integer operation over exact operands: both operands are widened,
    /// the operation computes in the wide carrier and the result is
    /// range-guarded, so the value a consumer reads is the mathematical one.
    /// A comparison is not arithmetic and is declined here; comparisons go
    /// through `wide_compare`.
    ///
    /// A product of two operands that came from `i64` (both in the `narrow`
    /// set) is a single `imul`: two `i64`s cannot overflow `i128`, so only
    /// the exact-range guard is needed. Any other product can overflow
    /// `i128` without a flag, and CLIF has no `i128` divide at all, so both
    /// go through runtime symbols whose traps use the runner's wording. A
    /// division whose operands both came from `i64` instead takes the exact
    /// `i64` floor path below, where `i64::MIN / -1` is the exact `2^63`.
    pub(super) fn wide_arithmetic(&mut self, op: MirBinOp, a: Value, b: Value) -> Lowered<Value> {
        let (a, b) = (self.widen(a), self.widen(b));
        // `narrow` holds the wide values `widen` produced, so after the two
        // widens it tells whether both operands are mathematically `i64`s.
        let both_narrow = self.narrow.contains(&a) && self.narrow.contains(&b);
        let result = match op {
            MirBinOp::Add => self.builder.ins().iadd(a, b),
            MirBinOp::Sub => self.builder.ins().isub(a, b),
            // Two `i64` operands cannot overflow the `i128` product; the
            // range guard below is the only check it needs.
            MirBinOp::Mul if both_narrow => self.builder.ins().imul(a, b),
            MirBinOp::Mul => {
                let (alo, ahi) = self.split_wide(a);
                let (blo, bhi) = self.split_wide(b);
                return self.runtime_wide(&abi::WIDE_MUL, &[alo, ahi, blo, bhi]);
            }
            MirBinOp::Div | MirBinOp::Mod => {
                let remainder = op == MirBinOp::Mod;
                // In-carrier operands take the exact `i64` floor path; a
                // wide operand needs the runtime divide.
                if both_narrow {
                    let a64 = self.builder.ins().ireduce(types::I64, a);
                    let b64 = self.builder.ins().ireduce(types::I64, b);
                    return self.floor_div_exact(a64, b64, remainder);
                }
                let (alo, ahi) = self.split_wide(a);
                let (blo, bhi) = self.split_wide(b);
                let flag = self.builder.ins().iconst(types::I32, i64::from(remainder));
                return self.runtime_wide(&abi::WIDE_DIV, &[alo, ahi, blo, bhi, flag]);
            }
            MirBinOp::BitAnd => self.builder.ins().band(a, b),
            MirBinOp::BitOr => self.builder.ins().bor(a, b),
            MirBinOp::BitXor => self.builder.ins().bxor(a, b),
            MirBinOp::Shl => return self.wide_shift_left(a, b),
            MirBinOp::Shr => return self.wide_shift_right(a, b),
            _ => return Err(Decline::new("integer operation")),
        };
        self.range_guard(result)?;
        Ok(result)
    }

    /// Exact floor division or floor remainder of two `i64` operands,
    /// returned in the wide carrier. `i64::MIN / -1` is `2^63` — inside the
    /// exact range, outside the `i64` carrier — so a divisor of `-1` divides
    /// by a stand-in `1` and the quotient is corrected by negating wide; the
    /// hardware divide never sees the overflow. A zero divisor traps, as
    /// every division does.
    fn floor_div_exact(&mut self, a: Value, b: Value, remainder: bool) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.trap_if(is_zero, "numerus division failed")?;
        let minus_one = self.builder.ins().iconst(types::I64, -1);
        let is_minus_one = self.builder.ins().icmp(IntCC::Equal, b, minus_one);
        // Divide by 1 where the divisor is -1: sdiv would trap on i64::MIN,
        // and the result is put right below.
        let one = self.builder.ins().iconst(types::I64, 1);
        let safe = self.builder.ins().select(is_minus_one, one, b);
        let quotient = self.builder.ins().sdiv(a, safe);
        let rest = self.builder.ins().srem(a, safe);
        // Truncating division floors by dropping one from the quotient when
        // a remainder is left and the operands' signs differ.
        let rest_nonzero = self.builder.ins().icmp(IntCC::NotEqual, rest, zero);
        let signs = self.builder.ins().bxor(rest, safe);
        let signs_differ = self.builder.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let adjust = self.builder.ins().band(rest_nonzero, signs_differ);
        let adjust_wide = self.builder.ins().uextend(types::I64, adjust);
        let floored = self.builder.ins().isub(quotient, adjust_wide);
        let floored_rest = {
            let corrected = self.builder.ins().iadd(rest, safe);
            self.builder.ins().select(adjust, corrected, rest)
        };
        if remainder {
            let chosen = self.builder.ins().select(is_minus_one, zero, floored_rest);
            return Ok(self.builder.ins().sextend(types::I128, chosen));
        }
        // The quotient of a division by -1 is -a; negated wide, because
        // -i64::MIN is 2^63.
        let wide_a = self.builder.ins().sextend(types::I128, a);
        let negated = self.builder.ins().ineg(wide_a);
        let wide_floored = self.builder.ins().sextend(types::I128, floored);
        Ok(self
            .builder
            .ins()
            .select(is_minus_one, negated, wide_floored))
    }

    /// `x ⇐ n` is `x · 2ⁿ`, both operands in the wide carrier: a negative
    /// count is an error, and a result past the exact range traps. A count
    /// above 64 with a nonzero `x` is already past the range — the smallest
    /// such product is `2^65` — while `0 · 2ⁿ` stays an exact 0, so the
    /// count is clamped to 0 only for the zero case.
    fn wide_shift_left(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.wide_const(0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, "negative shift count")?;
        let limit = self.wide_const(64);
        let large = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, count, limit);
        let nonzero = self.builder.ins().icmp(IntCC::NotEqual, a, zero);
        let too_far = self.builder.ins().band(large, nonzero);
        self.trap_if(too_far, trap_text::NUMERUS_OVERFLOW)?;
        let bounded = self.builder.ins().select(large, zero, count);
        let amount = self.builder.ins().ireduce(types::I64, bounded);
        // Bits carried past the 128-bit register vanish without a flag, so
        // the shift is undone and compared: it was exact precisely when the
        // value round-trips. The range guard after it catches a result that
        // fits `i128` but not the exact range.
        let moved = self.builder.ins().ishl(a, amount);
        let back = self.builder.ins().sshr(moved, amount);
        let lost = self.builder.ins().icmp(IntCC::NotEqual, back, a);
        self.trap_if(lost, trap_text::NUMERUS_OVERFLOW)?;
        self.range_guard(moved)?;
        Ok(moved)
    }

    /// `x ⇒ n` is `⌊x / 2ⁿ⌋`, both operands in the wide carrier: a negative
    /// count is an error. A count of 127 or more leaves only the sign, so it
    /// is clamped to 127 rather than left to the hardware, which masks an
    /// `i128` shift amount to its low seven bits and would fold a large
    /// count back into a small one.
    fn wide_shift_right(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.wide_const(0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, "negative shift count")?;
        let limit = self.wide_const(127);
        let large = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, count, limit);
        let bounded = self.builder.ins().select(large, limit, count);
        let amount = self.builder.ins().ireduce(types::I64, bounded);
        Ok(self.builder.ins().sshr(a, amount))
    }

    /// An integer comparison: the operands are widened when either is wide,
    /// because `icmp` needs one carrier and the sign extension preserves the
    /// mathematical value. A comparison never traps — both operands are
    /// already exact.
    pub(super) fn wide_compare(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        let (a, b) = if self.is_wide(a) || self.is_wide(b) {
            (self.widen(a), self.widen(b))
        } else {
            (a, b)
        };
        self.builder.ins().icmp(cc, a, b)
    }

    /// Negation in the wide carrier: `-i64::MIN` is the exact `2^63`, so the
    /// negation itself cannot fail and only the range guard applies.
    pub(super) fn wide_negate(&mut self, value: Value) -> Lowered<Value> {
        let value = self.widen(value);
        let negated = self.builder.ins().ineg(value);
        self.range_guard(negated)?;
        Ok(negated)
    }

    /// `¬x` is `-x - 1`, the infinite two's-complement reading of a number.
    /// Within the exact range only the flip of a value at or above `2^63`
    /// leaves the range (below its low end), so the flipped value is
    /// range-guarded.
    pub(super) fn wide_bit_not(&mut self, value: Value) -> Lowered<Value> {
        let value = self.widen(value);
        let flipped = self.builder.ins().bnot(value);
        self.range_guard(flipped)?;
        Ok(flipped)
    }

    /// Print a wide integer as one output line. The halves cross to the
    /// runtime rather than being narrowed first: the value may be one the
    /// `i64` carrier cannot hold.
    pub(super) fn print_wide(&mut self, stream: Value, value: Value) -> Lowered<()> {
        let (low, high) = self.split_wide(value);
        let reference = self.runtime_ref(&abi::PRINT_WIDE)?;
        self.builder.ins().call(
            reference,
            &[
                self.arena.expect("arena entry parameter"),
                stream,
                low,
                high,
            ],
        );
        Ok(())
    }

    /// Render a wide integer as a text handle, again without narrowing: the
    /// value may be beyond the `i64` carrier. The `Option` is the shared
    /// `call_runtime` shape; this symbol always returns a handle.
    pub(super) fn text_from_wide(&mut self, value: Value) -> Lowered<Option<Value>> {
        let (low, high) = self.split_wide(value);
        self.call_runtime(&abi::TEXT_FROM_WIDE, &[low, high])
    }
}
