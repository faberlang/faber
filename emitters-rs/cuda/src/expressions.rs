//! Expressions for the PTX printer.
//!
//! # Integers
//!
//! KIR integers are exact in the ether: width limits apply only at a store or
//! a conversion. As in the Metal printer, a sum, difference or product of two
//! 32-bit integers prints at `i64`, so the exact value is held. A store into a
//! local the narrowing pass has already re-typed to `i32` or `u32` prints the
//! add in that register: the low 32 bits of the exact sum are that instruction. A 64-bit signed
//! `+`, `-` or `*` reports the signed word's overflow and takes the fatal
//! arithmetic fault instead of wrapping. Every other integer arithmetic,
//! comparison or selection prints at the operands' type when both have the
//! same type, and at `i64` otherwise: each operand is sign- or zero-extended
//! first, so a 32-bit lane id and a 64-bit slot meet without losing a bit. A
//! `u32` meeting a `u64` is zero-extended to `u64`, which is exact. A `u64`
//! does not fit the `i64` the operands widen to, so in arithmetic and selection
//! a `u64` meets only a `u64` or a `u32`; a comparison of a `u64` with a signed
//! operand is exact anyway: a negative signed operand decides it, and otherwise
//! the two compare as `u64`.
//!
//! A program that means a 32-bit index says so with a conversion to a 32-bit
//! type (`radix_kir::build::expr::index`): the conversion reduces the exact
//! value, and reducing each operand first is the same word, so the `+`, `-`
//! and `*` under it print on `u32` ([`KernelPrinter::expr_reduced`]), where
//! overflow wraps. Range-proven unsigned arithmetic feeding a float conversion
//! can use the same reduction when every intermediate fits its carrier.

use crate::kernel::KernelPrinter;
use crate::types::{Class, Ty, Value};
use crate::{internal, not_yet};
use radix_kir::ir::{ArithOp, Axis, CompareOp, Constant, Rounding, StorePolicy, UnaryOp};
use radix_kir::printer::PrintError;
use radix_kir::types::AccessWidth;
use radix_kir::{Determinism, Expr, FAULT_FATAL_ARITHMETIC, KernelTier, ScalarType};

// Recognize only the exact, unsigned widened global coordinate. It is total
// for three u32 special registers, including when an enclosing loop is empty.
fn global_lane_axis(expr: &Expr) -> Option<Axis> {
    fn widened(expr: &Expr) -> Option<&Expr> {
        match expr {
            Expr::Convert {
                value,
                to: ScalarType::U64,
                policy: StorePolicy::Plain,
                ..
            } => Some(value),
            _ => None,
        }
    }
    let Expr::Arith(ArithOp::Add, product, thread) = expr else {
        return None;
    };
    let Expr::Arith(ArithOp::Mul, group, size) = product.as_ref() else {
        return None;
    };
    match (widened(group)?, widened(size)?, widened(thread)?) {
        (Expr::GroupId(a), Expr::GroupSize(b), Expr::ThreadId(c)) if a == b && b == c => Some(*a),
        _ => None,
    }
}

// A literal count, optionally widened by lane lowering.
pub(crate) fn immediate_count(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::Const(Constant::Int {
            value: value @ 0..=63,
            ..
        }) => Some(*value),
        Expr::Convert {
            value,
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            ..
        } => immediate_count(value),
        _ => None,
    }
}

// The low word of a 64-bit ring shift is independent of the discarded bits.
pub(crate) fn masked_word_shift(expr: &Expr) -> Option<(&Expr, i128)> {
    let Expr::Arith(ArithOp::BitAnd, shifted, mask) = expr else {
        return None;
    };
    if !matches!(
        mask.as_ref(),
        Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            value: 0xffff_ffff
        })
    ) {
        return None;
    }
    let Expr::Arith(ArithOp::WrapShl, value, count) = shifted.as_ref() else {
        return None;
    };
    let count = immediate_count(count)?;
    (count < 32).then_some((value, count))
}

impl KernelPrinter<'_> {
    // Only reduce unsigned arithmetic when every intermediate fits its original
    // carrier. This keeps overflow behavior intact while allowing the word
    // operations feeding a proven 32-bit float conversion to stay narrow.
    fn float_word_arithmetic(&mut self, expr: &Expr) -> bool {
        match expr {
            Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, a, b) => {
                self.facts.proven_in(expr, 0, i128::from(u64::MAX))
                    && self.float_word_arithmetic(a)
                    && self.float_word_arithmetic(b)
            }
            Expr::Var(var) => matches!(
                self.locals.get(var),
                Some(crate::kernel::Local::Widened(_, Ty::U64))
                    | Some(crate::kernel::Local::Value(Value { ty: Ty::U64, .. }))
                    | Some(crate::kernel::Local::Var(Value { ty: Ty::U64, .. }))
            ),
            Expr::Const(Constant::Int {
                ty: ScalarType::U64,
                ..
            }) => true,
            _ => false,
        }
    }

    /// A wide bitwise expression whose operands are already 32-bit words.
    pub(crate) fn is_word_bitwise(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Var(var) => {
                matches!(
                    self.locals.get(var),
                    Some(crate::kernel::Local::Widened(..))
                )
            }
            Expr::Convert {
                value,
                to: ScalarType::U64 | ScalarType::I64,
                policy: StorePolicy::Plain,
                ..
            } => self.is_u32_value(value),
            Expr::Const(Constant::Int {
                ty: ScalarType::U64 | ScalarType::I64,
                value,
            }) => (0..=i128::from(u32::MAX)).contains(value),
            Expr::Arith(ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor, a, b) => {
                self.is_word_bitwise(a)
                    && self.is_word_bitwise(b)
                    && self.word_wide_type(a) == self.word_wide_type(b)
            }
            Expr::Arith(ArithOp::Shr, value, count) => {
                immediate_count(count).is_some_and(|count| count < 32)
                    && self.is_word_bitwise(value)
            }
            _ => false,
        }
    }

    pub(crate) fn word_wide_type(&self, expr: &Expr) -> Option<Ty> {
        match expr {
            Expr::Var(var) => match self.locals.get(var) {
                Some(crate::kernel::Local::Widened(_, ty)) => Some(*ty),
                Some(crate::kernel::Local::Value(value) | crate::kernel::Local::Var(value))
                    if matches!(value.ty, Ty::I64 | Ty::U64) =>
                {
                    Some(value.ty)
                }
                _ => None,
            },
            Expr::ScalarOf(name) => self
                .scalars
                .get(name)
                .and_then(|value| matches!(value.ty, Ty::I64 | Ty::U64).then_some(value.ty)),
            Expr::FieldOf { param, field } => self
                .fields
                .get(&(param.clone(), field.clone()))
                .and_then(|value| matches!(value.ty, Ty::I64 | Ty::U64).then_some(value.ty)),
            Expr::Convert {
                to: ScalarType::I64,
                ..
            }
            | Expr::Const(Constant::Int {
                ty: ScalarType::I64,
                ..
            }) => Some(Ty::I64),
            Expr::Convert {
                to: ScalarType::U64,
                ..
            }
            | Expr::Const(Constant::Int {
                ty: ScalarType::U64,
                ..
            }) => Some(Ty::U64),
            Expr::Arith(_, a, _) => self.word_wide_type(a),
            _ => None,
        }
    }

    pub(crate) fn word_arith(&mut self, expr: &Expr) -> Result<Value, PrintError> {
        let Expr::Arith(op, a, b) = expr else {
            return Err(internal("expected word arithmetic"));
        };
        let mut operand = |value: &Expr| -> Result<Value, PrintError> {
            if self.is_word_bitwise(value) {
                self.word_bitwise(value)
            } else {
                let value = self.expr(value)?;
                self.reduce_narrow_word(&value)
            }
        };
        let a = operand(a)?;
        let b = operand(b)?;
        let out = self.fresh(Ty::U32);
        let op = match op {
            ArithOp::Add | ArithOp::WrapAdd => "add.u32",
            ArithOp::Sub | ArithOp::WrapSub => "sub.u32",
            ArithOp::WrapMul => "mul.lo.u32",
            _ => return Err(internal("expected word arithmetic")),
        };
        self.line(format!("{op} {}, {}, {};", out.reg, a.reg, b.reg));
        Ok(out)
    }

    fn is_u32_value(&self, value: &Expr) -> bool {
        match value {
            Expr::Bitcast {
                to: ScalarType::U32,
                ..
            }
            | Expr::Convert {
                to: ScalarType::U32,
                ..
            }
            | Expr::Const(Constant::Int {
                ty: ScalarType::U32,
                ..
            }) => true,
            Expr::Var(var) => {
                matches!(self.locals.get(var), Some(crate::kernel::Local::Value(value) | crate::kernel::Local::Var(value)) if value.ty == Ty::U32)
            }
            Expr::PackedLoad { .. } | Expr::FloatToBits { .. } => true,
            Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. } => true,
            Expr::FieldOf { param, field } => self
                .fields
                .get(&(param.clone(), field.clone()))
                .is_some_and(|value| value.ty == Ty::U32),
            Expr::Extract { vector, lane } => match vector.as_ref() {
                Expr::RangeOf(_) => true,
                Expr::Var(var) => self
                    .wide_vars
                    .get(var)
                    .and_then(|lanes| lanes.get(usize::from(*lane)))
                    .is_some_and(|value| value.ty == Ty::U32),
                Expr::FieldOf { param, field } => self
                    .vector_fields
                    .get(&(param.clone(), field.clone()))
                    .and_then(|lanes| lanes.get(usize::from(*lane)))
                    .is_some_and(|value| value.ty == Ty::U32),
                _ => false,
            },
            Expr::ScalarOf(name) => self
                .scalars
                .get(name)
                .is_some_and(|value| value.ty == Ty::U32),
            Expr::Load {
                from: radix_kir::ir::Place::Buffer { param, .. },
                width: AccessWidth::W1,
                ..
            } => self
                .buffers
                .get(param)
                .is_some_and(|buffer| buffer.elem == Ty::U32),
            Expr::Unary(UnaryOp::BitNot, value) => self.is_u32_value(value),
            Expr::Arith(
                ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor | ArithOp::Div | ArithOp::Rem,
                a,
                b,
            ) => self.is_u32_value(a) && self.is_u32_value(b),
            Expr::Arith(ArithOp::Shr, value, _) => self.is_u32_value(value),
            Expr::Select {
                then, otherwise, ..
            } => self.is_u32_value(then) && self.is_u32_value(otherwise),
            _ => false,
        }
    }

    pub(crate) fn word_bitwise(&mut self, expr: &Expr) -> Result<Value, PrintError> {
        match expr {
            Expr::Var(var) => match self.locals.get(var) {
                Some(crate::kernel::Local::Widened(word, _)) => Ok(word.clone()),
                _ => Err(internal("missing word-backed local")),
            },
            Expr::Convert { value, .. } => {
                let word = self.expr(value)?;
                if word.ty != Ty::U32 {
                    return Err(internal("expected a u32 word"));
                }
                Ok(word)
            }
            Expr::Const(Constant::Int { value, .. }) => {
                let out = self.fresh(Ty::U32);
                self.line(format!("mov.u32 {}, {value};", out.reg));
                Ok(out)
            }
            Expr::Arith(ArithOp::Shr, value, count) => {
                let count = immediate_count(count)
                    .ok_or_else(|| internal("expected an immediate shift"))?;
                let value = self.word_bitwise(value)?;
                let out = self.fresh(Ty::U32);
                self.line(format!("shr.u32 {}, {}, {count};", out.reg, value.reg));
                Ok(out)
            }
            Expr::Arith(op @ (ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor), a, b) => {
                let a = self.word_bitwise(a)?;
                let b = self.word_bitwise(b)?;
                let out = self.fresh(Ty::U32);
                let op = match op {
                    ArithOp::BitAnd => "and",
                    ArithOp::BitOr => "or",
                    _ => "xor",
                };
                self.line(format!("{op}.b32 {}, {}, {};", out.reg, a.reg, b.reg));
                Ok(out)
            }
            _ => Err(internal("not a word-backed bitwise expression")),
        }
    }

    /// Whether the tier flushes `f32` to zero and allows approximate forms.
    pub(crate) fn fast(&self) -> bool {
        matches!(self.tier, KernelTier::Relaxed | KernelTier::Unsafe)
    }

    /// The `.ftz` modifier of an `f32` instruction at this tier.
    pub(crate) fn ftz(&self, ty: Ty) -> &'static str {
        if ty == Ty::F32 && self.fast() {
            ".ftz"
        } else {
            ""
        }
    }

    /// The rounding modifier of a contractible `add`, `sub` or `mul`: none in
    /// a bounded program (the rounding is still to nearest even, and the
    /// backend may fuse), `.rn` in a deterministic one (an explicit rounding
    /// modifier is never contracted).
    pub(crate) fn contract(&self) -> &'static str {
        match self.determinism {
            Determinism::Bounded => "",
            Determinism::Deterministic => ".rn",
        }
    }

    /// A float instruction `op` of type `ty`, never contracted: `add.rn.f32`.
    pub(crate) fn exact_op(&self, op: &str, ty: Ty) -> String {
        format!("{op}.rn{}.{}", self.ftz(ty), ty.suffix())
    }

    /// A contractible float instruction: `add.f32` in a bounded program.
    pub(crate) fn contractible_op(&self, op: &str, ty: Ty) -> String {
        format!("{op}{}{}.{}", self.contract(), self.ftz(ty), ty.suffix())
    }

    /// An exact add, sub, or mul stored into a 32-bit local. Both operands
    /// already have that width, so the low 32 bits of the widened sum are the
    /// 32-bit instruction, unless typing flagged the site as able to leave the
    /// signed word (a `u32` product). A flagged site takes the widened checked
    /// path, and the caller narrows after the fault. A pair that is not
    /// already that width is widened exactly, as [`Self::arith`] does.
    pub(crate) fn expr_stored_narrow(
        &mut self,
        expr: &Expr,
        dest: Ty,
    ) -> Result<Value, PrintError> {
        let Expr::Arith(
            op @ (ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul),
            left,
            right,
        ) = expr
        else {
            return self.expr(expr);
        };
        let checked = self.checked_site(expr);
        let left = self.expr(left)?;
        let right = self.expr(right)?;
        if left.ty == dest && right.ty == dest && !checked {
            let out = self.fresh(dest);
            let text = match op {
                ArithOp::Add | ArithOp::WrapAdd => format!("add.{}", dest.suffix()),
                ArithOp::Sub | ArithOp::WrapSub => format!("sub.{}", dest.suffix()),
                _ => format!("mul.lo.{}", dest.suffix()),
            };
            self.line(format!("{text} {}, {}, {};", out.reg, left.reg, right.reg));
            return Ok(out);
        }
        self.arith(*op, checked, &left, &right)
    }

    pub(crate) fn expr(&mut self, expr: &Expr) -> Result<Value, PrintError> {
        if let Some(axis) = global_lane_axis(expr) {
            return Ok(self.global_lane(axis));
        }
        if let Some((value, count)) = masked_word_shift(expr) {
            let out = self.masked_shift_word(value, count)?;
            return self.convert(&out, Ty::U64, Rounding::NearestEven);
        }
        match expr {
            Expr::Const(constant) => self.constant(constant),
            Expr::Var(var) => self.local(*var),
            Expr::ScalarOf(name) => self
                .scalars
                .get(name)
                .cloned()
                .ok_or_else(|| internal(format!("scalar `{name}` is not a parameter"))),
            Expr::FieldOf { param, field } => self
                .fields
                .get(&(param.clone(), field.clone()))
                .cloned()
                .ok_or_else(|| internal(format!("record field `{param}.{field}` is not bound"))),
            Expr::Unary(op, a) => {
                let a = self.expr(a)?;
                self.unary(*op, &a)
            }
            Expr::Arith(ArithOp::Shr, a, b) if immediate_count(b).is_some() => {
                let Some(count) = immediate_count(b) else {
                    return Err(internal("missing immediate shift count"));
                };
                if count < 32
                    && let Expr::Var(var) = a.as_ref()
                    && let Some(crate::kernel::Local::Widened(word, wide)) =
                        self.locals.get(var).cloned()
                {
                    let out = self.fresh(Ty::U32);
                    self.line(format!("shr.u32 {}, {}, {count};", out.reg, word.reg));
                    return self.convert(&out, wide, Rounding::NearestEven);
                }
                let narrow = self.facts.proven_in(a, 0, i128::from(u32::MAX));
                if count < 32
                    && let Expr::Convert {
                        value,
                        to: to @ (ScalarType::U64 | ScalarType::I64),
                        policy: StorePolicy::Plain,
                        rounding,
                    } = a.as_ref()
                {
                    let inner = self.expr(value)?;
                    let ty = Ty::of_scalar(*to)?;
                    if inner.ty == Ty::U32 {
                        let out = self.fresh(Ty::U32);
                        self.line(format!("shr.u32 {}, {}, {count};", out.reg, inner.reg));
                        return self.convert(&out, ty, Rounding::NearestEven);
                    }
                    let a = self.convert_with(&inner, ty, StorePolicy::Plain, *rounding)?;
                    if narrow {
                        let word = self.reduce_narrow_word(&a)?;
                        let out = self.fresh(Ty::U32);
                        self.line(format!("shr.u32 {}, {}, {count};", out.reg, word.reg));
                        return self.convert(&out, ty, Rounding::NearestEven);
                    }
                    let out = self.fresh(ty);
                    self.line(format!(
                        "shr.{} {}, {}, {count};",
                        ty.suffix(),
                        out.reg,
                        a.reg
                    ));
                    return Ok(out);
                }
                let a = self.expr(a)?;
                if a.ty.is_word() && count < 32 {
                    let out = self.fresh(a.ty);
                    self.line(format!(
                        "shr.{} {}, {}, {count};",
                        a.ty.suffix(),
                        out.reg,
                        a.reg
                    ));
                    return Ok(out);
                }
                if a.ty.is_double_word() && narrow && count < 32 {
                    let word = self.reduce_narrow_word(&a)?;
                    let out = self.fresh(Ty::U32);
                    self.line(format!("shr.u32 {}, {}, {count};", out.reg, word.reg));
                    return self.convert(&out, a.ty, Rounding::NearestEven);
                }
                if a.ty.is_double_word() {
                    let out = self.fresh(a.ty);
                    self.line(format!(
                        "shr.{} {}, {}, {count};",
                        a.ty.suffix(),
                        out.reg,
                        a.reg
                    ));
                    return Ok(out);
                }
                let b = self.expr(b)?;
                let checked = self.checked_site(expr);
                self.arith(ArithOp::Shr, checked, &a, &b)
            }
            Expr::Arith(ArithOp::WrapShl, a, b) if immediate_count(b).is_some() => {
                let Some(count) = immediate_count(b) else {
                    return Err(internal("missing immediate shift count"));
                };
                let a = self.expr(a)?;
                if !a.ty.is_integer() {
                    return Err(not_yet("a shift of this type"));
                }
                let a = if a.ty.is_double_word() {
                    a
                } else {
                    self.convert(&a, Ty::I64, Rounding::NearestEven)?
                };
                let out = self.fresh(a.ty);
                self.line(format!("shl.b64 {}, {}, {count};", out.reg, a.reg));
                Ok(out)
            }
            // A tangent-style same-SSA pair can share the exact reduction.
            Expr::Arith(ArithOp::Div, a, b)
                if !self.fast()
                    && matches!((&**a, &**b),
                        (Expr::Math { func: radix_kir::ir::MathFn::Sin, args: sin },
                         Expr::Math { func: radix_kir::ir::MathFn::Cos, args: cos })
                        if sin.len() == 1 && sin == cos && matches!(sin[0], Expr::Var(_))) =>
            {
                let Expr::Math { args, .. } = &**a else {
                    return Err(internal("expected sine expression"));
                };
                let checked = self.checked_site(expr);
                let x = self.expr(&args[0])?;
                if matches!(x.ty, Ty::F32 | Ty::F64) {
                    let prog = if x.ty == Ty::F32 {
                        radix_kir_math::f32::sincos()
                    } else {
                        radix_kir_math::circular::sincos()
                    };
                    let outputs = self.expansion(&prog, &[x]);
                    self.arith(ArithOp::Div, checked, &outputs[0], &outputs[1])
                } else {
                    let left = self.expr(a)?;
                    let right = self.expr(b)?;
                    self.arith(ArithOp::Div, checked, &left, &right)
                }
            }
            Expr::Arith(op, a, b) => {
                let checked = self.checked_site(expr);
                let (nonnegative, positive, power) = if matches!(op, ArithOp::Div | ArithOp::Rem) {
                    let nonnegative = self.facts.range(a).0.is_some_and(|lo| lo >= 0);
                    let b_range = self.facts.range(b);
                    let positive = b_range.0.is_some_and(|lo| lo >= 1);
                    let power = match b_range {
                        (Some(lo), Some(hi)) if lo == hi => {
                            u64::try_from(lo).ok().filter(|n| n.is_power_of_two())
                        }
                        _ => None,
                    };
                    (nonnegative, positive, power)
                } else {
                    (false, false, None)
                };
                // Multiplication is commutative. A literal on the left has
                // no effects, so it can be evaluated after the other operand.
                let (lhs, rhs) = if *op == ArithOp::Mul
                    && constant_word(a).is_some()
                    && constant_word(b).is_none()
                {
                    (b, a)
                } else {
                    (a, b)
                };
                let a_value = self.expr(lhs)?;
                if matches!(op, ArithOp::Div | ArithOp::Rem)
                    && matches!(a_value.ty, Ty::U32 | Ty::U64)
                {
                    if let Some((divisor_ty, shift)) = unsigned_power_of_two(b) {
                        return self.unsigned_power_divide(*op, &a_value, divisor_ty, shift);
                    }
                }
                if *op == ArithOp::Mul
                    && !checked
                    && let Some((value, factor_ty)) = constant_word(rhs)
                    && value.is_power_of_two()
                    && (factor_ty != Ty::I32 || value <= i32::MAX as u64)
                    && (factor_ty != Ty::I64 || value <= i64::MAX as u64)
                    && let Some(result_ty) = match (a_value.ty, factor_ty) {
                        (Ty::U64, Ty::U64 | Ty::U32) | (Ty::U32, Ty::U64) => Some(Ty::U64),
                        (Ty::I32 | Ty::U32 | Ty::I64, Ty::I32 | Ty::U32 | Ty::I64) => Some(Ty::I64),
                        _ => None,
                    }
                {
                    // Exact 32-bit products widen before multiplying. U64
                    // products keep their low word, just like shl.b64.
                    let a = self.convert(&a_value, result_ty, Rounding::NearestEven)?;
                    let out = self.fresh(a.ty);
                    self.line(format!(
                        "shl.b64 {}, {}, {};",
                        out.reg,
                        a.reg,
                        value.ilog2()
                    ));
                    return Ok(out);
                }
                let b_value = self.expr(rhs)?;
                if matches!(op, ArithOp::Div | ArithOp::Rem)
                    && positive
                    && ((nonnegative && matches!(a_value.ty, Ty::I32 | Ty::I64))
                        || (power.is_some() && matches!(a_value.ty, Ty::U32 | Ty::U64)))
                    && a_value.ty == b_value.ty
                {
                    let ty = a_value.ty;
                    let out = self.fresh(ty);
                    if let Some(power) = power {
                        if *op == ArithOp::Div {
                            self.line(format!(
                                "shr.u{} {}, {}, {};",
                                if matches!(ty, Ty::I32 | Ty::U32) {
                                    32
                                } else {
                                    64
                                },
                                out.reg,
                                a_value.reg,
                                power.trailing_zeros()
                            ));
                        } else {
                            self.line(format!(
                                "and.{} {}, {}, {};",
                                bits(ty),
                                out.reg,
                                a_value.reg,
                                power - 1
                            ));
                        }
                    } else {
                        let name = if *op == ArithOp::Div { "div" } else { "rem" };
                        self.line(format!(
                            "{name}.u{} {}, {}, {};",
                            if matches!(ty, Ty::I32 | Ty::U32) {
                                32
                            } else {
                                64
                            },
                            out.reg,
                            a_value.reg,
                            b_value.reg
                        ));
                    }
                    if ty == Ty::I32 && *op == ArithOp::Div {
                        return self.convert(&out, Ty::I64, Rounding::NearestEven);
                    }
                    return Ok(out);
                }
                self.arith(*op, checked, &a_value, &b_value)
            }
            Expr::Fma(a, b, c) => {
                let (a, b, c) = (self.expr(a)?, self.expr(b)?, self.expr(c)?);
                if a.ty == Ty::F16 && b.ty == Ty::F16 && c.ty == Ty::F16 {
                    let out = self.fresh(Ty::F16);
                    self.line(format!(
                        "fma.rn.f16 {}, {}, {}, {};",
                        out.reg, a.reg, b.reg, c.reg
                    ));
                    return Ok(out);
                }
                if !a.ty.is_float() || b.ty != a.ty || c.ty != a.ty {
                    return Err(internal("fma of anything but one float type"));
                }
                let out = self.fresh(a.ty);
                let op = self.exact_op("fma", a.ty);
                self.line(format!(
                    "{op} {}, {}, {}, {};",
                    out.reg, a.reg, b.reg, c.reg
                ));
                Ok(out)
            }
            Expr::Compare(op, a, b) => {
                let (a, b) = (self.expr(a)?, self.expr(b)?);
                self.compare(*op, &a, &b)
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                // Both nonconstant operands are still evaluated, just as for a
                // general select; only the literal arm needs no register.
                let simple = match (then.as_ref(), otherwise.as_ref()) {
                    (_, Expr::Const(Constant::Bool(false))) => Some((then.as_ref(), "and.pred")),
                    (Expr::Const(Constant::Bool(true)), _) => Some((otherwise.as_ref(), "or.pred")),
                    _ => None,
                };
                if let Some((operand, op)) = simple {
                    let cond = self.expr(cond)?;
                    let operand = self.expr(operand)?;
                    if cond.ty != Ty::Bool || operand.ty != Ty::Bool {
                        return Err(internal(
                            "a select with a non-bool condition or branches of different types",
                        ));
                    }
                    let out = self.fresh(Ty::Bool);
                    self.line(format!("{op} {}, {}, {};", out.reg, cond.reg, operand.reg));
                    return Ok(out);
                }
                let (cond, then, otherwise) =
                    (self.expr(cond)?, self.expr(then)?, self.expr(otherwise)?);
                if then.ty == Ty::Decimal && otherwise.ty == Ty::Decimal && cond.ty == Ty::Bool {
                    return self.decimal_select(&cond, &then, &otherwise);
                }
                let (then, otherwise) = if then.ty.is_integer() && otherwise.ty.is_integer() {
                    self.unify_integers(&then, &otherwise, "a select")?
                } else {
                    (then, otherwise)
                };
                if cond.ty != Ty::Bool || then.ty != otherwise.ty {
                    return Err(internal(
                        "a select with a non-bool condition or branches of different types",
                    ));
                }
                Ok(self.select(&cond, &then, &otherwise))
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                let target = Ty::of_scalar(*to)?;
                // Saturating floor, or plain floor under its in-range
                // precondition, is PTX's round-down signed-word conversion.
                if target == Ty::I32
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Saturating)
                    && let Expr::Math {
                        func: radix_kir::ir::MathFn::Floor,
                        args,
                    } = value.as_ref()
                    && let [input] = args.as_slice()
                {
                    let input = self.expr(input)?;
                    if input.ty == Ty::F32 {
                        let out = self.fresh(Ty::I32);
                        self.line(format!("cvt.rmi.s32.f32 {}, {};", out.reg, input.reg));
                        return Ok(out);
                    }
                }
                let narrow = if matches!(target, Ty::F32 | Ty::F64)
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Saturating)
                {
                    if self
                        .facts
                        .proven_in(value, i128::from(i32::MIN), i128::from(i32::MAX))
                    {
                        Some(Ty::I32)
                    } else if self.facts.proven_in(value, 0, i128::from(u32::MAX)) {
                        Some(Ty::U32)
                    } else {
                        None
                    }
                } else {
                    None
                };
                // A plain or wrapping conversion to a 32-bit integer reduces the exact value:
                // arithmetic under it runs at 32 bits.
                let value = if matches!(target, Ty::I32 | Ty::U32)
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping)
                {
                    self.expr_reduced(value)?
                } else if let Some(word) = narrow
                    && matches!(
                        value.as_ref(),
                        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, _, _)
                    )
                    && self.float_word_arithmetic(value)
                {
                    let reduced = self.expr_reduced(value)?;
                    Value::new(reduced.reg, word)
                } else if let Some(word) = narrow
                    && let Expr::Var(var) = value.as_ref()
                    && matches!(
                        self.locals.get(var),
                        Some(crate::kernel::Local::Widened(..))
                    )
                {
                    let reduced = self.expr_reduced(value)?;
                    Value::new(reduced.reg, word)
                } else {
                    self.expr(value)?
                };
                let value = if let Some(word) = narrow
                    && matches!(value.ty, Ty::I64 | Ty::U64)
                {
                    self.convert(&value, word, Rounding::NearestEven)?
                } else {
                    value
                };
                if matches!((value.ty, target), (Ty::F32, Ty::F16) | (Ty::F16, Ty::F32))
                    && *policy == StorePolicy::Plain
                    && *rounding == Rounding::NearestEven
                {
                    let out = self.fresh(target);
                    let op = if target == Ty::F16 {
                        "cvt.rn.f16.f32"
                    } else {
                        "cvt.f32.f16"
                    };
                    self.line(format!("{op} {}, {};", out.reg, value.reg));
                    return Ok(out);
                }
                self.convert_with(&value, target, *policy, *rounding)
            }
            Expr::Math { func, args } => self.math(*func, args),
            Expr::Load { from, width, .. } => {
                if *width != AccessWidth::W1 {
                    return Err(not_yet("vector loads outside a dot"));
                }
                let addr = self.load_place(from)?;
                Ok(self.load_element(&addr))
            }
            Expr::Extract { vector, lane } => match vector.as_ref() {
                Expr::RangeOf(name) => {
                    let words = self
                        .ranges
                        .get(name)
                        .ok_or_else(|| internal(format!("range `{name}` is not a parameter")))?;
                    let Some(word) = words.get(usize::from(*lane)) else {
                        return Err(internal("a range lane past 1"));
                    };
                    Ok(Value::new(word.clone(), Ty::U32))
                }
                Expr::SlabOriginOf(buffer) => {
                    let words = self.slab_origins.get(buffer).ok_or_else(|| {
                        internal(format!("slab origin `{buffer}` is not a parameter"))
                    })?;
                    let Some(word) = words.get(usize::from(*lane)) else {
                        return Err(internal("a slab origin lane past 1"));
                    };
                    Ok(Value::new(word.clone(), Ty::U64))
                }
                Expr::Var(var) => self.wide_lane(*var, *lane),
                Expr::FieldOf { param, field } => self
                    .vector_fields
                    .get(&(param.clone(), field.clone()))
                    .and_then(|lanes| lanes.get(usize::from(*lane)))
                    .cloned()
                    .ok_or_else(|| {
                        internal(format!(
                            "vector record field `{param}.{field}` lane {lane} is not bound"
                        ))
                    }),
                _ => Err(not_yet("extract (vector values)")),
            },
            Expr::PackedLoad { from, width, align } => self.packed_load(from, *width, *align),
            Expr::IntDot {
                a,
                b,
                acc,
                a_signed,
                b_signed,
            } => self.int_dot((a, b, acc), (*a_signed, *b_signed)),
            Expr::FloatFromBits { bits, format } => self.float_from_bits(bits, *format),
            Expr::FloatToBits { value, format } => self.float_to_bits(value, *format),
            Expr::Bitcast { value, to } => {
                let value = self.expr(value)?;
                let to = Ty::of_scalar(*to)?;
                let bits = match (value.ty, to) {
                    (Ty::F32, Ty::U32) | (Ty::U32, Ty::F32) => "b32",
                    (Ty::F64, Ty::U64) | (Ty::U64, Ty::F64) => "b64",
                    _ => return Err(not_yet("a bitcast between these types")),
                };
                let out = self.fresh(to);
                self.line(format!("mov.{bits} {}, {};", out.reg, value.reg));
                Ok(out)
            }
            Expr::Dot { a, b, width, .. } => self.dot(a, b, *width),
            Expr::MulHi(a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if a.ty != b.ty || !matches!(a.ty, Ty::I64 | Ty::U64) {
                    return Err(not_yet("mul-hi of anything but two i64 or two u64"));
                }
                let out = self.fresh(a.ty);
                self.line(format!(
                    "mul.hi.{} {}, {}, {};",
                    a.ty.suffix(),
                    out.reg,
                    a.reg,
                    b.reg
                ));
                Ok(out)
            }
            Expr::Decimal { op, args } => self.decimal(*op, args),
            Expr::Word { .. } => Err(not_yet("legal word arithmetic")),
            Expr::Overflows { .. } => Err(not_yet("legal overflow test")),
            Expr::SubgroupBroadcast { value, lane }
            | Expr::SubgroupShuffle {
                value,
                src_lane: lane,
            } => {
                let value = self.expr(value)?;
                let lane = self.expr(lane)?;
                self.shuffle_from(&value, &lane)
            }
            Expr::WorkgroupBroadcast { value } => {
                let x = self.special("%tid.x");
                let y = self.special("%tid.y");
                let z = self.special("%tid.z");
                let combined = self.reg(Class::Word);
                self.line(format!("or.b32 {combined}, {}, {};", x.reg, y.reg));
                self.line(format!("or.b32 {combined}, {combined}, {};", z.reg));
                let first = self.reg(Class::Pred);
                self.line(format!("setp.eq.u32 {first}, {combined}, 0;"));
                let done = self.label();
                self.line(format!("@!{first} bra {done};"));
                let value = self.expr(value)?;
                let id = self.broadcasts;
                self.broadcasts += 1;
                let symbol = format!("{entry}_wb{id}", entry = self.entry);
                let bytes = value.ty.bytes();
                self.module.shared(&symbol, bytes.max(16), u64::from(bytes));
                let base = self.shared_base(&symbol);
                self.line(format!(
                    "st.shared.{} [{base}], {};",
                    value.ty.suffix(),
                    value.reg
                ));
                self.line(format!("{done}:"));
                self.line("bar.sync 0;");
                let out = self.fresh(value.ty);
                self.line(format!(
                    "ld.shared.{} {}, [{base}];",
                    value.ty.suffix(),
                    out.reg
                ));
                self.line("bar.sync 0;");
                Ok(out)
            }
            Expr::SubgroupLane => Ok(self.special("%laneid")),
            Expr::SubgroupWidth => {
                let out = self.fresh(Ty::U32);
                self.line(format!("mov.u32 {}, {};", out.reg, self.subgroup));
                Ok(out)
            }
            Expr::RangeOf(_) => Err(internal("a range value outside extract")),
            Expr::SlabOriginOf(_) => Err(internal("a slab origin value outside extract")),
            Expr::ThreadId(axis) => Ok(self.special(match axis {
                Axis::X => "%tid.x",
                Axis::Y => "%tid.y",
                Axis::Z => "%tid.z",
            })),
            Expr::GroupId(axis) => Ok(self.special(match axis {
                Axis::X => "%ctaid.x",
                Axis::Y => "%ctaid.y",
                Axis::Z => "%ctaid.z",
            })),
            Expr::GroupSize(axis) => Ok(self.special(match axis {
                Axis::X => "%ntid.x",
                Axis::Y => "%ntid.y",
                Axis::Z => "%ntid.z",
            })),
            Expr::ExtentOf { buffer, axis } => {
                let reg = self.extent_reg(buffer, *axis).ok_or_else(|| {
                    internal(format!("extent {buffer}.{axis} is not a parameter"))
                })?;
                Ok(Value::new(reg, Ty::U32))
            }
            // A pack is a vector value; the wide store gathers its lanes.
            Expr::Pack { .. } => Err(internal("a pack value outside a wide store")),
        }
    }

    /// `value` converted to the type of the local it is assigned to.
    pub(crate) fn convert_assigned(&mut self, value: &Value, to: Ty) -> Result<Value, PrintError> {
        self.convert(value, to, Rounding::NearestEven)
    }

    /// `expr` reduced modulo 2^32 when it is integer arithmetic of `+`, `-`
    /// and `*`: each operand is reduced and the operation runs on `u32`, where
    /// overflow wraps. Reducing each operand first gives the same word as
    /// reducing the exact result once, so a conversion to a 32-bit type (which
    /// reduces the exact value) computes a 32-bit index at 32 bits instead of
    /// at 64 and narrowing after. Every other expression prints as itself.
    pub(crate) fn expr_reduced(&mut self, expr: &Expr) -> Result<Value, PrintError> {
        if let Expr::Var(var) = expr
            && let Some(
                crate::kernel::Local::Widened(word, _) | crate::kernel::Local::ReducedWord(word),
            ) = self.locals.get(var)
        {
            return Ok(word.clone());
        }
        if let Expr::Arith(ArithOp::Shr, value, count) = expr
            && let Some(count) = immediate_count(count)
            && count < 32
            && self.is_word_bitwise(value)
        {
            let word = self.word_bitwise(value)?;
            let out = self.fresh(Ty::U32);
            self.line(format!("shr.u32 {}, {}, {count};", out.reg, word.reg));
            return Ok(out);
        }
        if let Some((value, count)) = masked_word_shift(expr) {
            return self.masked_shift_word(value, count);
        }
        if let Expr::Arith(ArithOp::WrapShl, value, count) = expr
            && let Some(count) = immediate_count(count)
            && count < 32
        {
            let word = self.low_shift_word(value, false)?;
            let out = self.fresh(Ty::U32);
            self.line(format!("shl.b32 {}, {}, {count};", out.reg, word.reg));
            return Ok(out);
        }
        if let Expr::Arith(ArithOp::Shr, value, count) = expr
            && let Some(count) = immediate_count(count)
            && count < 32
            && let Expr::Convert {
                value: inner,
                to: to @ (ScalarType::U64 | ScalarType::I64),
                policy: StorePolicy::Plain,
                rounding,
            } = value.as_ref()
        {
            let narrow = self.facts.proven_in(value, 0, i128::from(u32::MAX));
            let inner = self.expr(inner)?;
            if inner.ty == Ty::U32 {
                let out = self.fresh(Ty::U32);
                self.line(format!("shr.u32 {}, {}, {count};", out.reg, inner.reg));
                return Ok(out);
            }
            let ty = Ty::of_scalar(*to)?;
            let wide = self.convert_with(&inner, ty, StorePolicy::Plain, *rounding)?;
            if narrow {
                let word = self.reduce_narrow_word(&wide)?;
                let out = self.fresh(Ty::U32);
                self.line(format!("shr.u32 {}, {}, {count};", out.reg, word.reg));
                return Ok(out);
            }
            let out = self.fresh(ty);
            self.line(format!(
                "shr.{} {}, {}, {count};",
                ty.suffix(),
                out.reg,
                wide.reg
            ));
            return self.reduce_narrow_word(&out);
        }
        if let Expr::Arith(ArithOp::Shr, value, count) = expr
            && let Some(count) = immediate_count(count)
            && count < 32
            && self.facts.proven_in(value, 0, i128::from(u32::MAX))
        {
            let word = self.low_shift_word(value, false)?;
            let out = self.fresh(Ty::U32);
            self.line(format!("shr.u32 {}, {}, {count};", out.reg, word.reg));
            return Ok(out);
        }
        let Expr::Arith(
            op @ (ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul),
            a,
            b,
        ) = expr
        else {
            return self.expr(expr);
        };
        let a = if self.is_word_bitwise(a) {
            self.word_bitwise(a)?
        } else {
            self.expr_reduced(a)?
        };
        let b = if self.is_word_bitwise(b) {
            self.word_bitwise(b)?
        } else {
            self.expr_reduced(b)?
        };
        if !a.ty.is_integer() || !b.ty.is_integer() {
            let checked = self.checked_site(expr);
            return self.arith(*op, checked, &a, &b);
        }
        let word = |this: &mut Self, value: &Value| {
            if value.ty.is_word() {
                Ok(Value::new(value.reg.clone(), Ty::U32))
            } else {
                this.reduce_narrow_word(value)
            }
        };
        let (a, b) = (word(self, &a)?, word(self, &b)?);
        let out = self.fresh(Ty::U32);
        let text = match op {
            ArithOp::Add | ArithOp::WrapAdd => "add.u32",
            ArithOp::Sub | ArithOp::WrapSub => "sub.u32",
            _ => "mul.lo.u32",
        };
        self.line(format!("{text} {}, {}, {};", out.reg, a.reg, b.reg));
        Ok(out)
    }

    /// The low word, without widening an integer only to truncate it again.
    fn low_shift_word(&mut self, value: &Expr, require_u64: bool) -> Result<Value, PrintError> {
        if self.is_word_bitwise(value) {
            if require_u64 && self.word_wide_type(value) != Some(Ty::U64) {
                return Err(not_yet(
                    "bitand between a u64 and i64 (a u64 does not fit the i64 the operands widen to)",
                ));
            }
            return self.word_bitwise(value);
        }
        let input = if let Expr::Convert {
            value,
            to: to @ (ScalarType::U64 | ScalarType::I64),
            policy: StorePolicy::Plain,
            rounding,
        } = value
        {
            if require_u64 && *to != ScalarType::U64 {
                return Err(not_yet(
                    "bitand between a u64 and i64 (a u64 does not fit the i64 the operands widen to)",
                ));
            }
            let inner = self.expr(value)?;
            if inner.ty.is_integer() {
                inner
            } else {
                self.convert_with(&inner, Ty::of_scalar(*to)?, StorePolicy::Plain, *rounding)?
            }
        } else {
            let input = self.expr(value)?;
            if require_u64 && input.ty != Ty::U64 && input.ty.is_integer() {
                return Err(not_yet(
                    "bitand between a u64 and i64 (a u64 does not fit the i64 the operands widen to)",
                ));
            }
            input
        };
        if !input.ty.is_integer() {
            return Err(not_yet("a shift of this type"));
        }
        self.reduce_narrow_word(&input)
    }

    pub(crate) fn masked_shift_word(
        &mut self,
        value: &Expr,
        count: i128,
    ) -> Result<Value, PrintError> {
        let input = self.low_shift_word(value, true)?;
        let out = self.fresh(Ty::U32);
        self.line(format!("shl.b32 {}, {}, {count};", out.reg, input.reg));
        Ok(out)
    }

    fn unary(&mut self, op: UnaryOp, a: &Value) -> Result<Value, PrintError> {
        let out = self.fresh(a.ty);
        match (op, a.ty) {
            (UnaryOp::Neg, Ty::F32 | Ty::F64) => {
                self.line(format!(
                    "neg{}.{} {}, {};",
                    self.ftz(a.ty),
                    a.ty.suffix(),
                    out.reg,
                    a.reg
                ));
            }
            (UnaryOp::Neg, Ty::I64) => {
                self.line(format!("neg.{} {}, {};", a.ty.suffix(), out.reg, a.reg))
            }
            // The negation of the lowest `i32` is not an `i32`: it is negated at 64 bits.
            (UnaryOp::Neg, Ty::I32) => {
                let wide = self.convert(a, Ty::I64, Rounding::NearestEven)?;
                let out = self.fresh(Ty::I64);
                self.line(format!("neg.s64 {}, {};", out.reg, wide.reg));
                return Ok(out);
            }
            (UnaryOp::Not, Ty::Bool) => self.line(format!("not.pred {}, {};", out.reg, a.reg)),
            (UnaryOp::BitNot, _) => return Err(not_yet("bitnot (raw-bits types)")),
            (op, _) => return Err(not_yet(format!("{} of this type", op.name()))),
        }
        Ok(out)
    }

    /// Take the fatal arithmetic fault when the signed 64-bit `+`, `-` or `*`
    /// in `out` left the signed word.
    fn check_signed_64(
        &mut self,
        op: ArithOp,
        out: &Value,
        a: &Value,
        b: &Value,
    ) -> Result<(), PrintError> {
        if self.fault.is_none() {
            return Err(not_yet(
                "a 64-bit signed arithmetic overflow with no fault record",
            ));
        }
        let bad = self.reg(Class::Pred);
        match op {
            ArithOp::Add | ArithOp::Sub => {
                // Addition overflows when both operands share a sign and the
                // result's sign differs from the left operand's; subtraction
                // when the operands' signs differ and the result's differs
                // from the left operand's. Predicate equality is an `xor`.
                let a_neg = self.reg(Class::Pred);
                let b_neg = self.reg(Class::Pred);
                let result_neg = self.reg(Class::Pred);
                self.line(format!("setp.lt.s64 {a_neg}, {}, 0;", a.reg));
                self.line(format!("setp.lt.s64 {b_neg}, {}, 0;", b.reg));
                self.line(format!("setp.lt.s64 {result_neg}, {}, 0;", out.reg));
                let compared = self.reg(Class::Pred);
                self.line(format!("xor.pred {compared}, {a_neg}, {b_neg};"));
                if op == ArithOp::Add {
                    self.line(format!("not.pred {compared}, {compared};"));
                }
                let changed = self.reg(Class::Pred);
                self.line(format!("xor.pred {changed}, {result_neg}, {a_neg};"));
                self.line(format!("and.pred {bad}, {compared}, {changed};"));
            }
            _ => {
                // The high word of the product is the sign extension of the
                // low word exactly when the product fits the signed word.
                let high = self.reg(Class::Double);
                let sign = self.reg(Class::Double);
                self.line(format!("mul.hi.s64 {high}, {}, {};", a.reg, b.reg));
                self.line(format!("shr.s64 {sign}, {}, 63;", out.reg));
                self.line(format!("setp.ne.s64 {bad}, {high}, {sign};"));
            }
        }
        let good = self.label();
        self.line(format!("@!{bad} bra {good};"));
        self.fault(&radix_kir::ir::FaultRecord {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })?;
        self.start_block(&good);
        Ok(())
    }

    /// `Div` or `Rem` by a compile-time unsigned power of two `2^shift`: the
    /// quotient is a shift right and the remainder a mask, both by an
    /// immediate. The two operands meet at the unsigned word one of them is
    /// held at, so a `u32` dividend beside a `u64` divisor widens without a
    /// sign first. A power of two is never zero, so neither form has a
    /// division to define.
    fn unsigned_power_divide(
        &mut self,
        op: ArithOp,
        a: &Value,
        divisor_ty: Ty,
        shift: u32,
    ) -> Result<Value, PrintError> {
        let ty = if a.ty == Ty::U64 || divisor_ty == Ty::U64 {
            Ty::U64
        } else {
            Ty::U32
        };
        let a = if a.ty == ty {
            a.clone()
        } else {
            self.convert(a, ty, Rounding::NearestEven)?
        };
        let out = self.fresh(ty);
        if op == ArithOp::Div {
            self.line(format!(
                "shr.{} {}, {}, {shift};",
                ty.suffix(),
                out.reg,
                a.reg
            ));
        } else {
            self.line(format!(
                "and.{} {}, {}, {};",
                bits(ty),
                out.reg,
                a.reg,
                (1u128 << shift) - 1
            ));
        }
        Ok(out)
    }

    fn arith(
        &mut self,
        op: ArithOp,
        checked: bool,
        a: &Value,
        b: &Value,
    ) -> Result<Value, PrintError> {
        // A shift keeps its own operand's type: the count's type decides
        // nothing, so the operands are not unified.
        if matches!(op, ArithOp::Shr | ArithOp::WrapShl) {
            return self.shift(op, a, b);
        }
        if matches!(op, ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul) {
            return self.ring(op, a, b);
        }
        let (a, b) = &if a.ty.is_integer() && b.ty.is_integer() {
            // An exact sum, difference or product of two 32-bit operands can leave
            // 32 bits. Signed division handles its widened quotient separately.
            let leaves_32_bits = match op {
                ArithOp::Add | ArithOp::Sub | ArithOp::Mul => matches!(a.ty, Ty::I32 | Ty::U32),
                _ => false,
            };
            if leaves_32_bits && a.ty == b.ty {
                (
                    self.convert(a, Ty::I64, Rounding::NearestEven)?,
                    self.convert(b, Ty::I64, Rounding::NearestEven)?,
                )
            } else {
                self.unify_integers(a, b, op.name())?
            }
        } else {
            (a.clone(), b.clone())
        };
        if a.ty != b.ty {
            return Err(internal(format!(
                "arithmetic between different types {} and {}",
                a.ty.name(),
                b.ty.name(),
            )));
        }
        let ty = a.ty;
        if matches!(op, ArithOp::Div | ArithOp::Rem) && matches!(ty, Ty::I32 | Ty::I64) {
            return self.floor_divide(op == ArithOp::Div, a, b);
        }
        let out = self.fresh(ty);
        let text = match (op, ty) {
            (ArithOp::Add, ty) if ty.is_float() => self.contractible_op("add", ty),
            (ArithOp::Sub, ty) if ty.is_float() => self.contractible_op("sub", ty),
            (ArithOp::Mul, ty) if ty.is_float() => self.contractible_op("mul", ty),
            (ArithOp::Div, Ty::F32) if self.fast() => "div.approx.ftz.f32".to_owned(),
            (ArithOp::Div, ty) if ty.is_float() => format!("div.rn.{}", ty.suffix()),
            (ArithOp::Add, ty) if ty.is_integer() => format!("add.{}", ty.suffix()),
            (ArithOp::Sub, ty) if ty.is_integer() => format!("sub.{}", ty.suffix()),
            (ArithOp::Mul, ty) if ty.is_integer() => format!("mul.lo.{}", ty.suffix()),
            // The lane lowering writes the fault for a zero divisor ahead of
            // the division (a thread exit), so the printed division is only
            // kept defined: PTX never traps on an integer division.
            (ArithOp::Div | ArithOp::Rem, Ty::U32 | Ty::U64) => {
                let name = if op == ArithOp::Div { "div" } else { "rem" };
                format!("{name}.{}", ty.suffix())
            }
            (ArithOp::BitAnd, ty) if ty.is_integer() => format!("and.{}", bits(ty)),
            (ArithOp::BitOr, ty) if ty.is_integer() => format!("or.{}", bits(ty)),
            (ArithOp::BitXor, ty) if ty.is_integer() => format!("xor.{}", bits(ty)),
            (ArithOp::And, Ty::Bool) => "and.pred".to_owned(),
            (ArithOp::Or, Ty::Bool) => "or.pred".to_owned(),
            (ArithOp::Shl, _) => {
                return Err(not_yet("an exact left shift (its lost bits need a fault)"));
            }
            (op, _) => return Err(not_yet(format!("{} of this type", op.name()))),
        };
        self.line(format!("{text} {}, {}, {};", out.reg, a.reg, b.reg));
        if ty == Ty::I64 && checked {
            self.check_signed_64(op, &out, a, b)?;
        }
        Ok(out)
    }

    /// Whether typing flagged this exact expression as able to leave the
    /// signed 64-bit word: the same classification that makes the stage's
    /// fault record exist, so a flagged site always has the record to fault
    /// through. Unflagged sites need no check.
    pub(crate) fn checked_site(&mut self, expr: &Expr) -> bool {
        self.signed_sites
            .contains(&(std::ptr::from_ref(expr) as usize))
            && !self
                .facts
                .proven_in(expr, i128::from(i64::MIN), i128::from(i64::MAX))
    }

    /// `WrapAdd`, `WrapSub` and `WrapMul`: the ring operations of a modular
    /// word, on the 64-bit word. A narrower operand widens exactly (by its own
    /// sign) and the 64-bit instruction wraps, so the result is the
    /// two's-complement residue modulo 2^64; `u64` and `i64` are the same word.
    /// The result is `u64` only when both operands are.
    fn ring(&mut self, op: ArithOp, a: &Value, b: &Value) -> Result<Value, PrintError> {
        if !a.ty.is_integer() || !b.ty.is_integer() {
            return Err(not_yet(format!("{} of this type", op.name())));
        }
        let ty = if a.ty == Ty::U64 && b.ty == Ty::U64 {
            Ty::U64
        } else {
            Ty::I64
        };
        let mut word = |value: &Value| {
            if value.ty.is_double_word() {
                Ok(value.clone())
            } else {
                self.convert(value, Ty::I64, Rounding::NearestEven)
            }
        };
        let (a, b) = (word(a)?, word(b)?);
        let out = self.fresh(ty);
        let text = match op {
            ArithOp::WrapAdd => "add",
            ArithOp::WrapSub => "sub",
            _ => "mul.lo",
        };
        self.line(format!(
            "{text}.{} {}, {}, {};",
            ty.suffix(),
            out.reg,
            a.reg,
            b.reg
        ));
        Ok(out)
    }

    /// Signed `/` or `%` as floor division: the quotient rounds toward
    /// negative infinity and the remainder takes the divisor's sign, as on the
    /// host. PTX divides toward zero, so the quotient and remainder are
    /// adjusted when the remainder is nonzero and its sign differs from the
    /// divisor's. A divisor of `0` or `-1` is replaced by `1` for the hardware
    /// division, which keeps `MIN / -1` defined: `x / -1` is then the
    /// negation of `x` and `x % -1` is `0`. A zero divisor and the quotient
    /// `MIN / -1` (not an `i64`) are faults the lane lowering writes ahead of
    /// the division, so only their defined result is printed here: `0` for
    /// both quotients and for the remainder of a zero divisor, as on the other
    /// printers.
    fn floor_divide(&mut self, quotient: bool, a: &Value, b: &Value) -> Result<Value, PrintError> {
        let ty = a.ty;
        let sfx = ty.suffix();
        let unsigned = if ty.is_double_word() { "u64" } else { "u32" };
        let class = ty.class();
        let (one, shifted, safe) = (self.reg(class), self.reg(class), self.reg(class));
        let (bad, negative, inexact, adjust) = (
            self.reg(Class::Pred),
            self.reg(Class::Pred),
            self.reg(Class::Pred),
            self.reg(Class::Pred),
        );
        let (q, r, signs) = (self.reg(class), self.reg(class), self.reg(class));
        self.line(format!("mov.{sfx} {one}, 1;"));
        // `b + 1` is `0` or `1` as an unsigned value exactly for `-1` and `0`.
        self.line(format!("add.{sfx} {shifted}, {}, {one};", b.reg));
        self.line(format!("setp.le.{unsigned} {bad}, {shifted}, {one};"));
        self.line(format!("selp.{sfx} {safe}, {one}, {}, {bad};", b.reg));
        if quotient {
            let product = self.reg(class);
            self.line(format!("div.{sfx} {q}, {}, {safe};", a.reg));
            self.line(format!("mul.lo.{sfx} {product}, {q}, {safe};"));
            self.line(format!("sub.{sfx} {r}, {}, {product};", a.reg));
        } else {
            self.line(format!("rem.{sfx} {r}, {}, {safe};", a.reg));
        }
        self.line(format!("xor.{} {signs}, {r}, {safe};", bits(ty)));
        self.line(format!("setp.lt.{sfx} {negative}, {signs}, 0;"));
        self.line(format!("setp.ne.{sfx} {inexact}, {r}, 0;"));
        self.line(format!("and.pred {adjust}, {negative}, {inexact};"));
        if quotient && ty == Ty::I32 {
            let lowered = self.reg(class);
            let floored = self.reg(class);
            self.line(format!("sub.{sfx} {lowered}, {q}, {one};"));
            self.line(format!("selp.{sfx} {floored}, {lowered}, {q}, {adjust};"));
            let wide_floor =
                self.convert(&Value::new(floored, ty), Ty::I64, Rounding::NearestEven)?;
            let wide_a = self.convert(a, Ty::I64, Rounding::NearestEven)?;
            let negated = self.reg(Ty::I64.class());
            let minus_one = self.reg(Class::Pred);
            let by_zero = self.reg(Class::Pred);
            let selected = self.reg(Ty::I64.class());
            let out = self.fresh(Ty::I64);
            self.line(format!("neg.s64 {negated}, {};", wide_a.reg));
            self.line(format!("setp.eq.s32 {minus_one}, {}, -1;", b.reg));
            self.line(format!(
                "selp.s64 {selected}, {negated}, {}, {minus_one};",
                wide_floor.reg
            ));
            self.line(format!("setp.eq.s32 {by_zero}, {}, 0;", b.reg));
            self.line(format!("selp.s64 {}, 0, {selected}, {by_zero};", out.reg));
            return Ok(out);
        }
        let out = self.fresh(ty);
        if quotient {
            let (lowered, floored, negated, minus_one) = (
                self.reg(class),
                self.reg(class),
                self.reg(class),
                self.reg(Class::Pred),
            );
            self.line(format!("sub.{sfx} {lowered}, {q}, {one};"));
            self.line(format!("selp.{sfx} {floored}, {lowered}, {q}, {adjust};"));
            self.line(format!("neg.{sfx} {negated}, {};", a.reg));
            self.line(format!("setp.eq.{sfx} {minus_one}, {}, -1;", b.reg));
            // `-x == x` only for the lowest word and for zero: `MIN / -1` is
            // kept defined as `0`, and so is a zero divisor.
            let (lost, kept, by_minus_one, by_zero) = (
                self.reg(Class::Pred),
                self.reg(class),
                self.reg(class),
                self.reg(Class::Pred),
            );
            self.line(format!("setp.eq.{sfx} {lost}, {negated}, {};", a.reg));
            self.line(format!("selp.{sfx} {kept}, 0, {negated}, {lost};"));
            self.line(format!(
                "selp.{sfx} {by_minus_one}, {kept}, {floored}, {minus_one};"
            ));
            self.line(format!("setp.eq.{sfx} {by_zero}, {}, 0;", b.reg));
            self.line(format!(
                "selp.{sfx} {}, 0, {by_minus_one}, {by_zero};",
                out.reg
            ));
        } else {
            let raised = self.reg(class);
            self.line(format!("add.{sfx} {raised}, {r}, {safe};"));
            self.line(format!("selp.{sfx} {}, {raised}, {r}, {adjust};", out.reg));
        }
        Ok(out)
    }

    /// `Shr` and `WrapShl` at the type's own width. PTX clamps a shift count
    /// above the register width to the width, so a shift by the width or more
    /// gives zeros (an unsigned or left shift) or the sign (a signed right
    /// shift), as KIR states. The count is a 32-bit operand: a 64-bit count is
    /// clamped to 64 first. A negative count is a fault in KIR, which the lane
    /// lowering writes ahead of the shift.
    fn shift(&mut self, op: ArithOp, a: &Value, b: &Value) -> Result<Value, PrintError> {
        if !a.ty.is_integer() || !b.ty.is_integer() {
            return Err(not_yet("a shift of this type"));
        }
        // `WrapShl` is the 64-bit ring: a narrower operand widens exactly.
        let widened;
        let a = if op == ArithOp::WrapShl && !a.ty.is_double_word() {
            widened = self.convert(a, Ty::I64, Rounding::NearestEven)?;
            &widened
        } else {
            a
        };
        let ty = a.ty;
        let count = if b.ty.is_double_word() {
            let clamped = self.reg(Class::Double);
            self.line(format!("min.u64 {clamped}, {}, 64;", b.reg));
            let count = self.fresh(Ty::U32);
            self.line(format!("cvt.u32.u64 {}, {clamped};", count.reg));
            count.reg
        } else {
            b.reg.clone()
        };
        let out = self.fresh(ty);
        let text = if op == ArithOp::Shr {
            format!("shr.{}", ty.suffix())
        } else {
            format!("shl.{}", bits(ty))
        };
        self.line(format!("{text} {}, {}, {count};", out.reg, a.reg));
        Ok(out)
    }

    fn compare(&mut self, op: CompareOp, a: &Value, b: &Value) -> Result<Value, PrintError> {
        if a.ty.is_integer() && b.ty.is_integer() && a.ty != b.ty {
            if a.ty == Ty::U64 && matches!(b.ty, Ty::I32 | Ty::I64) {
                return self.compare_unsigned_signed(op, a, b, false);
            }
            if b.ty == Ty::U64 && matches!(a.ty, Ty::I32 | Ty::I64) {
                return self.compare_unsigned_signed(op, b, a, true);
            }
            let (a, b) = self.unify_integers(a, b, "a comparison")?;
            return self.compare(op, &a, &b);
        }
        if a.ty != b.ty {
            return Err(internal(format!(
                "a comparison between different types {} and {}",
                a.ty.name(),
                b.ty.name(),
            )));
        }
        let out = self.fresh(Ty::Bool);
        if a.ty == Ty::Bool {
            match op {
                CompareOp::Eq | CompareOp::Ne => {
                    self.line(format!("xor.pred {}, {}, {};", out.reg, a.reg, b.reg));
                    if op == CompareOp::Eq {
                        self.line(format!("not.pred {0}, {0};", out.reg));
                    }
                    return Ok(out);
                }
                _ => return Err(not_yet("an ordering comparison of bools")),
            }
        }
        let name = if a.ty.is_float() {
            // Ordered comparisons, and `!=` true for NaN: the IEEE relations.
            match op {
                CompareOp::Eq => "eq",
                CompareOp::Ne => "neu",
                CompareOp::Lt => "lt",
                CompareOp::Le => "le",
                CompareOp::Gt => "gt",
                CompareOp::Ge => "ge",
            }
        } else {
            match op {
                CompareOp::Eq => "eq",
                CompareOp::Ne => "ne",
                CompareOp::Lt => "lt",
                CompareOp::Le => "le",
                CompareOp::Gt => "gt",
                CompareOp::Ge => "ge",
            }
        };
        self.line(format!(
            "setp.{name}{}.{} {}, {}, {};",
            self.ftz(a.ty),
            a.ty.suffix(),
            out.reg,
            a.reg,
            b.reg
        ));
        Ok(out)
    }

    /// Two integer operands as one type: unchanged when both have the same
    /// type, a `u32` beside a `u64` zero-extended to `u64`, and otherwise both
    /// widened to `i64` (a `u64` beside a signed operand is refused: it does
    /// not fit the `i64`).
    fn unify_integers(
        &mut self,
        a: &Value,
        b: &Value,
        what: &str,
    ) -> Result<(Value, Value), PrintError> {
        if a.ty == b.ty {
            return Ok((a.clone(), b.clone()));
        }
        let to = match (a.ty, b.ty) {
            (Ty::U64, Ty::U32) | (Ty::U32, Ty::U64) => Ty::U64,
            (Ty::U64, other) | (other, Ty::U64) => {
                return Err(not_yet(format!(
                    "{what} between a u64 and {} (a u64 does not fit the i64 the operands widen to)",
                    other.name()
                )));
            }
            _ => Ty::I64,
        };
        Ok((
            self.convert(a, to, Rounding::NearestEven)?,
            self.convert(b, to, Rounding::NearestEven)?,
        ))
    }

    /// `unsigned op signed` (or, `swapped`, `signed op unsigned`) exactly: a
    /// negative signed operand is below every unsigned value, and otherwise
    /// the two compare as `u64`.
    fn compare_unsigned_signed(
        &mut self,
        op: CompareOp,
        unsigned: &Value,
        signed: &Value,
        swapped: bool,
    ) -> Result<Value, PrintError> {
        let signed = self.convert(signed, Ty::I64, Rounding::NearestEven)?;
        let zero = self.reg(Class::Double);
        self.line(format!("mov.s64 {zero}, 0;"));
        let negative = self.fresh(Ty::Bool);
        self.line(format!(
            "setp.lt.s64 {}, {}, {zero};",
            negative.reg, signed.reg
        ));
        let as_unsigned = Value::new(signed.reg, Ty::U64);
        let ordered = if swapped {
            self.compare(op, &as_unsigned, unsigned)?
        } else {
            self.compare(op, unsigned, &as_unsigned)?
        };
        // What a negative signed operand makes of the comparison: the
        // unsigned side is the greater.
        let unsigned_greater = match op {
            CompareOp::Eq => false,
            CompareOp::Ne => true,
            CompareOp::Lt | CompareOp::Le => swapped,
            CompareOp::Gt | CompareOp::Ge => !swapped,
        };
        let out = self.fresh(Ty::Bool);
        if unsigned_greater {
            self.line(format!(
                "or.pred {}, {}, {};",
                out.reg, negative.reg, ordered.reg
            ));
        } else {
            let positive = self.reg(Class::Pred);
            self.line(format!("not.pred {positive}, {};", negative.reg));
            self.line(format!(
                "and.pred {}, {positive}, {};",
                out.reg, ordered.reg
            ));
        }
        Ok(out)
    }

    /// `cond ? a : b`.
    pub(crate) fn select(&mut self, cond: &Value, a: &Value, b: &Value) -> Value {
        let out = self.fresh(a.ty);
        if a.ty == Ty::Bool {
            let (taken, not_cond, other) = (
                self.reg(Class::Pred),
                self.reg(Class::Pred),
                self.reg(Class::Pred),
            );
            self.line(format!("and.pred {taken}, {}, {};", cond.reg, a.reg));
            self.line(format!("not.pred {not_cond}, {};", cond.reg));
            self.line(format!("and.pred {other}, {not_cond}, {};", b.reg));
            self.line(format!("or.pred {}, {taken}, {other};", out.reg));
        } else {
            self.line(format!(
                "selp.{} {}, {}, {}, {};",
                a.ty.suffix(),
                out.reg,
                a.reg,
                b.reg,
                cond.reg
            ));
        }
        out
    }

    /// `value` converted to `target` under `policy` and `rounding`. A narrow
    /// `target` is reduced, clamped or checked in a 32-bit register of its
    /// signedness ([`Ty::value`]).
    pub(crate) fn convert_with(
        &mut self,
        value: &Value,
        target: Ty,
        policy: StorePolicy,
        rounding: Rounding,
    ) -> Result<Value, PrintError> {
        let to = target.value()?;
        if !value.ty.is_number() || !to.is_number() {
            return Err(not_yet("a conversion to or from bool"));
        }
        let refused = || {
            not_yet(format!(
                "convert with the {} policy from {} to {}",
                policy.name(),
                value.ty.name(),
                target.name()
            ))
        };
        match (value.ty.is_integer(), to.is_integer()) {
            (true, true) => match policy {
                // The extension or truncation `cvt` makes keeps the value
                // modulo the narrower width.
                StorePolicy::Plain | StorePolicy::Wrapping if target.is_narrow() => {
                    self.reduce_narrow(value, target)
                }
                StorePolicy::Plain | StorePolicy::Wrapping => self.convert(value, to, rounding),
                StorePolicy::Saturating => {
                    let clamped = self.saturate(value, target)?;
                    self.convert(&clamped, to, rounding)
                }
                StorePolicy::Trapping | StorePolicy::Ranged { .. } => Err(refused()),
            },
            // A float to an integer truncates toward zero, and the hardware
            // conversion saturates (a NaN is zero), which is the saturating
            // policy and, for a value that fits, the plain one.
            (false, true) if matches!(policy, StorePolicy::Plain | StorePolicy::Saturating) => {
                let truncated = if target.is_narrow() {
                    self.convert(value, Ty::I32, rounding)?
                } else {
                    self.convert(value, to, rounding)?
                };
                if !target.is_narrow() {
                    Ok(truncated)
                } else if policy == StorePolicy::Saturating {
                    let clamped = self.saturate(&truncated, target)?;
                    self.convert(&clamped, to, rounding)
                } else {
                    self.reduce_narrow(&truncated, target)
                }
            }
            (false, true) => Err(refused()),
            // A float cell follows its container: nothing clamps or wraps.
            (_, false) if matches!(policy, StorePolicy::Plain | StorePolicy::Saturating) => {
                self.convert(value, to, rounding)
            }
            (_, false) => Err(refused()),
        }
    }

    fn convert(&mut self, value: &Value, to: Ty, rounding: Rounding) -> Result<Value, PrintError> {
        let from = value.ty;
        if !from.is_number() || !to.is_number() {
            return Err(not_yet("a conversion to or from bool"));
        }
        if from == to
            || (from.is_word() && to.is_word())
            || (from.is_double_word() && to.is_double_word())
        {
            return Ok(Value::new(value.reg.clone(), to));
        }
        let rm = match rounding {
            Rounding::NearestEven => "rn",
            Rounding::TowardZero => "rz",
        };
        let out = self.fresh(to);
        let text = match (from, to) {
            (Ty::U32, Ty::U64) => "cvt.u64.u32".to_owned(),
            (Ty::I32, Ty::U64 | Ty::I64) => "cvt.s64.s32".to_owned(),
            (Ty::U64, Ty::I32) => "cvt.s32.u64".to_owned(),
            (Ty::U64, Ty::U32) => "cvt.u32.u64".to_owned(),
            (Ty::U32, Ty::I64) => "cvt.s64.u32".to_owned(),
            (Ty::I64, Ty::I32) => "cvt.s32.s64".to_owned(),
            (Ty::I64, Ty::U32) => "cvt.u32.s64".to_owned(),
            (from, to) if from.is_integer() && to.is_float() => {
                format!("cvt.{rm}.{}.{}", to.suffix(), from.suffix())
            }
            (from, to) if from.is_float() && to.is_integer() => {
                format!("cvt.rzi.{}.{}", to.suffix(), from.suffix())
            }
            (Ty::F32, Ty::F64) => "cvt.f64.f32".to_owned(),
            (Ty::F64, Ty::F32) => format!("cvt.{rm}.f32.f64"),
            _ => return Err(not_yet("this conversion")),
        };
        self.line(format!("{text} {}, {};", out.reg, value.reg));
        Ok(out)
    }
}

/// The bit-type suffix of an integer type, for the logic instructions.
fn bits(ty: Ty) -> &'static str {
    if ty.is_double_word() { "b64" } else { "b32" }
}

/// The unsigned word a compile-time divisor is held at and its power-of-two
/// shift, when the divisor is a constant `2^shift` of `u32` or `u64`. A plain
/// or wrapping conversion on the way narrows the constant modulo its target
/// width, exactly as the register the divisor would otherwise be moved into.
fn unsigned_power_of_two(expr: &Expr) -> Option<(Ty, u32)> {
    let (value, ty) = constant_word(expr)?;
    if !matches!(ty, Ty::U32 | Ty::U64) || !value.is_power_of_two() {
        return None;
    }
    Some((ty, value.ilog2()))
}

/// The constant value of an integer expression and the type it is held at,
/// after its plain or wrapping conversions.
fn constant_word(expr: &Expr) -> Option<(u64, Ty)> {
    match expr {
        Expr::Const(Constant::Int { ty, value }) => {
            let ty = Ty::of_scalar(*ty).ok()?;
            let (low, high) = crate::cells::bounds(ty);
            if !(low..=high).contains(value) {
                return None;
            }
            // Preserve the signed value's two's-complement residue for a
            // subsequent unsigned conversion; its target width masks it below.
            Some((*value as u64, ty))
        }
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain | StorePolicy::Wrapping,
            ..
        } => {
            let (value, _) = constant_word(value)?;
            let to = Ty::of_scalar(*to).ok()?;
            let mask = match to {
                Ty::U32 => u64::from(u32::MAX),
                Ty::U64 => u64::MAX,
                _ => return None,
            };
            Some((value & mask, to))
        }
        _ => None,
    }
}
