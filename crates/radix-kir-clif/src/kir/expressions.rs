//! Expressions: constants, arithmetic, comparison, selection, conversion,
//! loads and the lane's ids.

use super::lane::{Lane, Local};
use super::numeric::mask_bits;
use super::values::{
    Val, bits_mask, is_bits, is_integer, is_packed_vector, is_u64, scalar_carrier,
};
use super::words::Word;
use super::{internal, not_yet};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use radix_kir::Size;
use radix_kir::ir::{ArithOp, Axis, CompareOp, Constant, DotOrder, Expr, UnaryOp};
use radix_kir::printer::PrintError;
use radix_kir::semantics::bits_width;
use radix_kir::types::VectorWidth;
use radix_kir::types::{ScalarType, Type};

impl Lane<'_, '_> {
    /// A scalar field of a record-typed scalar parameter: a load at the
    /// field's byte offset from the packed bytes the parameter row points at.
    fn record_field(&mut self, param: &str, field: &str) -> Result<Val, PrintError> {
        let (base, offset, field_ty) = {
            let record = self.scalars.get(param).ok_or_else(|| {
                internal(format!(
                    "record `{param}`, which the kernel does not declare"
                ))
            })?;
            let (Type::Record(layout), Some(&base)) = (&record.ty, record.parts.first()) else {
                return Err(internal(format!("`{param}` is not a record parameter")));
            };
            let field_layout = layout
                .fields
                .iter()
                .find(|f| f.name == field)
                .ok_or_else(|| internal(format!("record `{param}` has no field `{field}`")))?;
            (base, field_layout.offset, field_layout.ty.clone())
        };
        match field_ty {
            Type::Scalar(scalar) => {
                scalar_carrier(scalar)?;
                let at = self.b.ins().iadd_imm_s(base, i64::from(offset));
                Ok(self.load_scalar(scalar, at))
            }
            Type::Vector { elem, width } => {
                scalar_carrier(elem)?;
                let elem_bytes = elem.size_bytes();
                let mut parts = Vec::with_capacity(width.lanes() as usize);
                for lane in 0..width.lanes() {
                    let at = self
                        .b
                        .ins()
                        .iadd_imm_s(base, i64::from(offset + lane * elem_bytes));
                    parts.push(self.load_scalar(elem, at).one());
                }
                Ok(self.from_lanes(field_ty, parts))
            }
            _ => Err(not_yet("a record field that is not a scalar or vector")),
        }
    }

    /// The scalar value of lane `lane` of `vector`, whether the vector travels
    /// packed in one `f32x4` value or one carrier per lane.
    pub(super) fn vector_lane(&mut self, vector: &Val, lane: u8) -> Result<Val, PrintError> {
        let Type::Vector { elem, .. } = vector.ty else {
            return Err(internal("a lane of a value that is not a vector"));
        };
        let part = if is_packed_vector(&vector.ty) {
            self.b.ins().extractlane(vector.parts[0], lane)
        } else {
            vector.parts[usize::from(lane)]
        };
        Ok(Val::scalar(elem, part))
    }

    pub fn expr(&mut self, expr: &Expr) -> Result<Val, PrintError> {
        match expr {
            Expr::Const(constant) => self.constant(constant),
            Expr::Var(var) => match self.locals.get(var) {
                Some(Local::Value(value)) => Ok(value.clone()),
                Some(Local::Var { ty, vars }) => {
                    let ty = ty.clone();
                    let vars = vars.clone();
                    let word = match self.var_words.get(var).copied().unwrap_or(Word::Signed) {
                        Word::Mixed => {
                            return Err(not_yet(
                                "a mutable local joining an unsigned word with a signed word",
                            ));
                        }
                        word => word,
                    };
                    let mut parts = Vec::with_capacity(vars.len());
                    for v in &vars {
                        let part = self.b.use_var(*v);
                        parts.push(self.mark(part, word));
                    }
                    Ok(Val { ty, parts })
                }
                None => Err(internal(format!(
                    "a read of v{}, which is not bound",
                    var.0
                ))),
            },
            Expr::ScalarOf(name) => self.scalars.get(name).cloned().ok_or_else(|| {
                internal(format!(
                    "scalar `{name}`, which the kernel does not declare"
                ))
            }),
            Expr::FieldOf { param, field } => self.record_field(param, field),
            Expr::Unary(op, a) => {
                let a = self.expr(a)?;
                self.unary(*op, &a)
            }
            // The scalar tangent lowering is sin(x) / cos(x), with a bound
            // variable as x. Fuse only this pure same-SSA shape at the exact tier.
            Expr::Arith(ArithOp::Div, a, b)
                if self.program.tier == radix_kir::KernelTier::Default
                    && matches!((&**a, &**b),
                        (Expr::Math { func: radix_kir::ir::MathFn::Sin, args: sin },
                         Expr::Math { func: radix_kir::ir::MathFn::Cos, args: cos })
                        if sin.len() == 1 && sin == cos && matches!(sin[0], Expr::Var(_))) =>
            {
                let Expr::Math { args, .. } = &**a else {
                    return Err(internal("expected sine expression"));
                };
                let x = self.expr(&args[0])?;
                if matches!(x.scalar_type(), Some(ScalarType::F32 | ScalarType::F64)) {
                    let (sin, cos) = self.sincos(&x)?;
                    self.arith(ArithOp::Div, &sin, &cos)
                } else {
                    let a = self.expr(a)?;
                    let b = self.expr(b)?;
                    self.arith(ArithOp::Div, &a, &b)
                }
            }
            Expr::Arith(ArithOp::And, a, b) => self.short_circuit(a, b, true),
            Expr::Arith(ArithOp::Or, a, b) => self.short_circuit(a, b, false),
            Expr::Arith(op, a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                self.arith(*op, &a, &b)
            }
            Expr::Fma(a, b, c) => {
                let (a, b, c) = (self.expr(a)?, self.expr(b)?, self.expr(c)?);
                if a.ty == Type::Scalar(ScalarType::F16) && b.ty == a.ty && c.ty == a.ty {
                    let result = self.call_f16_fma(a.one(), b.one(), c.one())?;
                    return Ok(Val::scalar(ScalarType::F16, result));
                }
                // A scalar multiplicand over a vector addend is broadcast: four
                // columns of a row share one multiplier, one `f32x4` value.
                let a = match (&a.ty, &b.ty) {
                    (Type::Scalar(_), Type::Vector { width, .. }) if b.ty == c.ty => {
                        let lane = a.one();
                        self.from_lanes(b.ty.clone(), vec![lane; width.lanes() as usize])
                    }
                    _ => a,
                };
                if a.parts.len() != b.parts.len() || a.parts.len() != c.parts.len() {
                    return Err(internal("an fma of values with different carriers"));
                }
                // One fused multiply-add per carrier: the packed `f32x4` carrier
                // is four independent lanes in one instruction, and every other
                // value keeps its carrier count.
                let mut parts = Vec::with_capacity(a.parts.len());
                for lane in 0..a.parts.len() {
                    parts.push(
                        self.b
                            .ins()
                            .fma(a.parts[lane], b.parts[lane], c.parts[lane]),
                    );
                }
                Ok(Val { ty: a.ty, parts })
            }
            Expr::Compare(op, a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                self.compare(*op, &a, &b)
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => self.select(cond, then, otherwise),
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                let value = self.expr(value)?;
                self.convert(value, *to, *policy, *rounding)
            }
            Expr::Math { func, args } => {
                let args = args
                    .iter()
                    .map(|arg| self.expr(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                self.math(*func, &args)
            }
            Expr::Load { from, width, .. } => self.load_place(from, *width),
            Expr::Extract { vector, lane } => {
                let vector = self.expr(vector)?;
                self.vector_lane(&vector, *lane)
            }
            Expr::Pack { lanes } => {
                let mut values = Vec::with_capacity(lanes.len());
                let mut elem = None;
                for lane in lanes {
                    let value = self.expr(lane)?;
                    let Some(scalar) = value.scalar_type() else {
                        return Err(internal("a pack lane that is not a scalar"));
                    };
                    if elem.is_some_and(|elem| elem != scalar) {
                        return Err(internal("a pack whose lanes are of different types"));
                    }
                    elem = Some(scalar);
                    values.push(value.one());
                }
                let width = match lanes.len() {
                    2 => VectorWidth::W2,
                    4 => VectorWidth::W4,
                    _ => return Err(internal("a pack of fewer than two or more than four lanes")),
                };
                let Some(elem) = elem else {
                    return Err(internal("a pack of no lanes"));
                };
                Ok(self.from_lanes(Type::Vector { elem, width }, values))
            }
            Expr::Dot { a, b, width, order } => {
                let DotOrder::Target = order;
                let (a, b) = (self.expr(a)?, self.expr(b)?);
                let Type::Vector { elem, .. } = a.ty else {
                    return Err(internal("a dot of values that are not vectors"));
                };
                let lanes = width.lanes() as usize;
                if elem.is_float() {
                    // Ascending fused multiply-adds: the order a printer without a
                    // native dot writes. The lanes are extracted one by one, so a
                    // packed vector gives the same bits as four scalar lanes.
                    let first = self.vector_lane(&a, 0)?;
                    let second = self.vector_lane(&b, 0)?;
                    let mut acc = self.b.ins().fmul(first.one(), second.one());
                    for lane in 1..lanes {
                        let lane = u8::try_from(lane).expect("a lane index below four");
                        let x = self.vector_lane(&a, lane)?;
                        let y = self.vector_lane(&b, lane)?;
                        acc = self.b.ins().fma(x.one(), y.one(), acc);
                    }
                    return Ok(Val::scalar(elem, acc));
                }
                if !is_integer(elem) {
                    return Err(not_yet("a dot of non-numeric vectors"));
                }
                let mut acc = if is_u64(elem) {
                    let (prod, overflow) = self.b.ins().umul_overflow(a.parts[0], b.parts[0]);
                    self.fatal_if(overflow, self.fatal_arith);
                    prod
                } else {
                    self.checked(Overflow::Mul, a.parts[0], b.parts[0])
                };
                for lane in 1..lanes {
                    if is_u64(elem) {
                        let (prod, mul_ov) =
                            self.b.ins().umul_overflow(a.parts[lane], b.parts[lane]);
                        self.fatal_if(mul_ov, self.fatal_arith);
                        let (sum, add_ov) = self.b.ins().uadd_overflow(acc, prod);
                        self.fatal_if(add_ov, self.fatal_arith);
                        acc = sum;
                    } else {
                        let prod = self.checked(Overflow::Mul, a.parts[lane], b.parts[lane]);
                        acc = self.checked(Overflow::Add, acc, prod);
                    }
                }
                Ok(Val::int(elem, acc))
            }
            Expr::PackedLoad { from, width, .. } => self.packed_load(from, *width),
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
                self.bitcast(&value, *to)
            }
            Expr::MulHi(a, b) => {
                let (a, b) = (self.expr(a)?, self.expr(b)?);
                let Some(ty) = a.scalar_type() else {
                    return Err(internal("a mul-hi of values that are not scalars"));
                };
                let (x, y) = (a.one(), b.one());
                // The validator admits 64-bit integers: the high word of the
                // product, read unsigned for a `u64` and signed for an `i64`.
                let high = match ty {
                    ScalarType::U64 => self.b.ins().umulhi(x, y),
                    ScalarType::I64 => self.b.ins().smulhi(x, y),
                    other => return Err(not_yet(format!("a mul-hi of {other}"))),
                };
                Ok(Val::scalar(ty, high))
            }
            Expr::Decimal { op, args } => self.decimal(*op, args),
            Expr::Word { .. } => Err(not_yet("legal word arithmetic")),
            Expr::Overflows { .. } => Err(not_yet("legal overflow test")),
            Expr::ThreadId(axis) => Ok(self.lane_id(*axis, LaneId::Thread)),
            Expr::GroupId(axis) => Ok(self.lane_id(*axis, LaneId::Group)),
            Expr::GroupSize(axis) => Ok(self.lane_id(*axis, LaneId::Size)),
            Expr::ExtentOf { buffer, axis } => self
                .extents
                .get(&(buffer.clone(), *axis))
                .map(|value| Val::int(ScalarType::U32, *value))
                .ok_or_else(|| {
                    internal(format!(
                        "an extent {buffer}.{axis}, which the kernel does not declare"
                    ))
                }),
            Expr::RangeOf(name) => self.ranges.get(name).cloned().ok_or_else(|| {
                internal(format!("range `{name}`, which the kernel does not declare"))
            }),
            Expr::SlabOriginOf(buffer) => self.slab_origins.get(buffer).cloned().ok_or_else(|| {
                internal(format!(
                    "slab origin `{buffer}`, which the kernel does not declare"
                ))
            }),
            // On CPU (`Target::cranelift().subgroup_width == 1`), every subgroup is a single lane.
            Expr::SubgroupLane => Ok(Val::int(
                ScalarType::U32,
                self.b.ins().iconst(types::I64, 0),
            )),
            Expr::SubgroupWidth => Ok(Val::int(
                ScalarType::U32,
                self.b.ins().iconst(types::I64, 1),
            )),
            Expr::SubgroupBroadcast { value, lane }
            | Expr::SubgroupShuffle {
                value,
                src_lane: lane,
            } => {
                let value = self.expr(value)?;
                let _ = self.expr(lane)?;
                Ok(value)
            }
            // The Cranelift target has no workgroup-scope shared memory, so it
            // cannot broadcast a lane's value; a serial lowering would be
            // wrong for a real multi-lane workgroup.
            Expr::WorkgroupBroadcast { .. } => Err(not_yet(
                "a workgroup broadcast (no workgroup shared memory)",
            )),
        }
    }

    fn constant(&mut self, constant: &Constant) -> Result<Val, PrintError> {
        match constant {
            Constant::Bool(value) => {
                let value = self.b.ins().iconst(types::I8, i64::from(*value));
                Ok(Val::boolean(value))
            }
            Constant::Int { ty, value } => {
                scalar_carrier(*ty)?;
                // A `u64` or a raw 64-bit word is a pattern: its top bit may be set.
                let value = if *ty == ScalarType::U64 || bits_width(*ty) == Some(64) {
                    u64::try_from(*value)
                        .map(u64::cast_signed)
                        .map_err(|_| internal("an integer constant beyond 64 bits"))?
                } else {
                    i64::try_from(*value)
                        .map_err(|_| internal("an integer constant beyond 64 bits"))?
                };
                let value = if is_bits(*ty) {
                    value & bits_mask(*ty)
                } else {
                    value
                };
                let word = if *ty == ScalarType::U64 || bits_width(*ty) == Some(64) {
                    Word::Unsigned
                } else if value >= 0 {
                    Word::Narrow
                } else {
                    Word::Signed
                };
                let iconst = self.b.ins().iconst(types::I64, value);
                Ok(Val::int(*ty, self.mark(iconst, word)))
            }
            Constant::Float { ty, value } => {
                scalar_carrier(*ty)?;
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "an f32 literal rounds to nearest"
                )]
                let value = if *ty == ScalarType::F32 {
                    self.b.ins().f32const(*value as f32)
                } else {
                    self.b.ins().f64const(*value)
                };
                Ok(Val::scalar(*ty, value))
            }
        }
    }

    /// The bits of `value` as `to`: an `f32` is its 32-bit pattern as a `u32`
    /// (zero-extended in the integer carrier), an `f64` its 64-bit pattern.
    fn bitcast(&mut self, value: &Val, to: ScalarType) -> Result<Val, PrintError> {
        let flags = MemFlagsData::new();
        let x = value.one();
        let bits = match (value.scalar_type(), to) {
            (Some(ScalarType::F32), ScalarType::U32) => {
                let word = self.b.ins().bitcast(types::I32, flags, x);
                self.b.ins().uextend(types::I64, word)
            }
            (Some(ScalarType::F64), ScalarType::U64) => self.b.ins().bitcast(types::I64, flags, x),
            (Some(ScalarType::U32), ScalarType::F32) => {
                let word = self.b.ins().ireduce(types::I32, x);
                self.b.ins().bitcast(types::F32, flags, word)
            }
            (Some(ScalarType::U64), ScalarType::F64) => self.b.ins().bitcast(types::F64, flags, x),
            _ => return Err(not_yet("a bitcast between these types")),
        };
        Ok(Val::scalar(to, bits))
    }

    fn unary(&mut self, op: UnaryOp, a: &Val) -> Result<Val, PrintError> {
        let Some(ty) = a.scalar_type() else {
            return Err(internal(
                "a unary operation on a value that is not a scalar",
            ));
        };
        let x = a.one();
        let value = match op {
            UnaryOp::Neg if ty.is_float() => self.b.ins().fneg(x),
            UnaryOp::Neg if is_u64(ty) || self.word(x) == Word::Unsigned => {
                // Only zero has a non-negative negation.
                let zero = self.b.ins().iconst(types::I64, 0);
                let nonzero = self.b.ins().icmp(IntCC::NotEqual, x, zero);
                self.fatal_if(nonzero, self.fatal_arith);
                x
            }
            UnaryOp::Neg => {
                let zero = self.b.ins().iconst(types::I64, 0);
                self.checked(Overflow::Sub, zero, x)
            }
            UnaryOp::BitNot if is_u64(ty) => {
                return Err(not_yet(
                    "the complement of a u64 (a negative number has no u64 value)",
                ));
            }
            UnaryOp::Not => self.b.ins().bxor_imm_s(x, 1),
            UnaryOp::BitNot if is_bits(ty) => {
                let flipped = self.b.ins().bnot(x);
                mask_bits(self, flipped, ty)
            }
            UnaryOp::BitNot => self.b.ins().bnot(x),
        };
        Ok(Val::scalar(ty, value))
    }

    /// An exact 64-bit operation: the result, or a fatal arithmetic status
    /// when the exact value leaves 64 bits.
    pub fn checked(&mut self, op: Overflow, x: Value, y: Value) -> Value {
        let (value, overflow) = match op {
            Overflow::Add => self.b.ins().sadd_overflow(x, y),
            Overflow::Sub => self.b.ins().ssub_overflow(x, y),
            Overflow::Mul => self.b.ins().smul_overflow(x, y),
        };
        self.fatal_if(overflow, self.fatal_arith);
        value
    }

    fn arith(&mut self, op: ArithOp, a: &Val, b: &Val) -> Result<Val, PrintError> {
        let (Some(ty), Some(rhs)) = (a.scalar_type(), b.scalar_type()) else {
            return Err(internal("arithmetic on values that are not scalars"));
        };
        let (x, y) = (a.one(), b.one());
        let (wa, wb) = (self.word(x), self.word(y));
        let value = if ty.is_float() {
            match op {
                ArithOp::Add => self.b.ins().fadd(x, y),
                ArithOp::Sub => self.b.ins().fsub(x, y),
                ArithOp::Mul => self.b.ins().fmul(x, y),
                ArithOp::Div => self.b.ins().fdiv(x, y),
                other => return Err(not_yet(format!("float {}", other.name()))),
            }
        } else if is_bits(ty) {
            self.bits_arith(op, ty, x, y, rhs)?
        } else if op == ArithOp::WrapShl && is_integer(ty) && is_integer(rhs) {
            self.wrap_shl(x, y, is_u64(rhs))
        } else if is_u64(ty) || is_u64(rhs) {
            if !(is_u64(ty) && is_u64(rhs)) && !wrapping_op(op) {
                return Err(not_yet("arithmetic between a u64 and another integer type"));
            }
            self.unsigned_arith(op, x, y)?
        } else if is_integer(ty)
            && matches!(op, ArithOp::Mul | ArithOp::WrapMul)
            && Word::wide_product(wa, wb, ty, rhs)
        {
            // The exact product of two loaded (or already wide) 32-bit operands
            // fits in 64 bits, so one `imul` is exact and bit 63 is a value bit,
            // never an overflow.
            let product = self.b.ins().imul(x, y);
            let value = self.mark(product, Word::Unsigned);
            return Ok(Val::scalar(ty, value));
        } else if is_integer(ty) && (wa == Word::Unsigned || wb == Word::Unsigned) {
            // An unsigned 64-bit word of a narrow type (the exact product of two
            // loaded `u32` operands) is never read as signed.
            let (value, word) = self.word_arith(op, ty, rhs, x, y, wa, wb)?;
            return Ok(Val::scalar(ty, self.mark(value, word)));
        } else if is_integer(ty) {
            self.integer_arith(op, x, y)?
        } else {
            return Err(not_yet(format!("{} of {ty}", op.name())));
        };
        let word = self.result_word(op, ty, wa, wb);
        Ok(Val::scalar(ty, self.mark(value, word)))
    }

    /// The interpretation of an exact (nonnegative-operand) integer result: a
    /// `u64` result is an unsigned word whatever its operands carry; a sum,
    /// product, quotient, remainder, right shift or bit operation of
    /// nonnegative words stays nonnegative; and anything else may be negative.
    fn result_word(&self, op: ArithOp, ty: ScalarType, wa: Word, wb: Word) -> Word {
        if Word::of_type(ty) == Word::Unsigned {
            return Word::Unsigned;
        }
        match op {
            ArithOp::Add
            | ArithOp::Mul
            | ArithOp::Div
            | ArithOp::Rem
            | ArithOp::Shr
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
                if wa.nonneg() && wb.nonneg() =>
            {
                wa.join(wb)
            }
            _ => Word::Signed,
        }
    }

    /// Arithmetic on an unsigned 64-bit word carried by a narrow integer type
    /// (the exact product of two loaded `u32` operands). A sum, a narrow
    /// product, a division, a remainder, a right shift and the bit operations
    /// of nonnegative words keep the word unsigned. A consumer with no
    /// unsigned lowering (a subtraction, a division or shift by a possibly
    /// negative word) lowers exactly on the signed path, which the word may
    /// enter only when it fits the signed carrier: otherwise the exact value
    /// leaves 64 bits there, a fatal arithmetic status at the consumer, never
    /// a fault at the multiplication and never a reinterpreted result.
    fn word_arith(
        &mut self,
        op: ArithOp,
        ty: ScalarType,
        rhs: ScalarType,
        x: Value,
        y: Value,
        wa: Word,
        wb: Word,
    ) -> Result<(Value, Word), PrintError> {
        let nonneg = wa.nonneg() && wb.nonneg();
        let narrow = ty.size_bytes() <= 4 && rhs.size_bytes() <= 4;
        Ok(match op {
            ArithOp::Add if nonneg => {
                let (value, carry) = self.b.ins().uadd_overflow(x, y);
                self.fatal_if(carry, self.fatal_arith);
                (value, Word::Unsigned)
            }
            ArithOp::Mul | ArithOp::WrapMul if nonneg && narrow => {
                // The product of two 32-bit operands is exact in 64 bits: bit 63
                // is a value bit, never an overflow.
                (self.b.ins().imul(x, y), Word::Unsigned)
            }
            ArithOp::Div | ArithOp::Rem | ArithOp::Shr if nonneg => {
                (self.unsigned_arith(op, x, y)?, Word::Unsigned)
            }
            ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapShl
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor => (self.integer_arith(op, x, y)?, Word::Unsigned),
            ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::WrapMul
            | ArithOp::Div
            | ArithOp::Rem
            | ArithOp::Shl
            | ArithOp::Shr => {
                return Err(not_yet("an unsigned word in a signed consumer"));
            }
            ArithOp::And | ArithOp::Or => {
                return Err(internal("a boolean operation on integers"));
            }
        })
    }

    /// The ring left shift: a count of 64 or more gives zero. A negative count
    /// is a fatal status, unless the count is a `u64` (its pattern is unsigned).
    fn wrap_shl(&mut self, x: Value, y: Value, count_is_unsigned: bool) -> Value {
        let zero = self.b.ins().iconst(types::I64, 0);
        if !count_is_unsigned {
            let negative = self.b.ins().icmp(IntCC::SignedLessThan, y, zero);
            self.fatal_if(negative, self.fatal_arith);
        }
        let sixty_four = self.b.ins().iconst(types::I64, 64);
        let beyond = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, y, sixty_four);
        let amount = self.b.ins().select(beyond, zero, y);
        let shifted = self.b.ins().ishl(x, amount);
        self.b.ins().select(beyond, zero, shifted)
    }

    fn integer_arith(&mut self, op: ArithOp, x: Value, y: Value) -> Result<Value, PrintError> {
        Ok(match op {
            ArithOp::Add => self.checked(Overflow::Add, x, y),
            ArithOp::Sub => self.checked(Overflow::Sub, x, y),
            ArithOp::Mul => self.checked(Overflow::Mul, x, y),
            ArithOp::WrapAdd => self.b.ins().iadd(x, y),
            ArithOp::WrapSub => self.b.ins().isub(x, y),
            ArithOp::WrapMul => self.b.ins().imul(x, y),
            ArithOp::WrapShl => self.wrap_shl(x, y, false),
            ArithOp::BitAnd => self.b.ins().band(x, y),
            ArithOp::BitOr => self.b.ins().bor(x, y),
            ArithOp::BitXor => self.b.ins().bxor(x, y),
            ArithOp::Div | ArithOp::Rem => self.floor_divide(op == ArithOp::Div, x, y),
            ArithOp::Shl => {
                // The count is 0..=63 and the shifted value must be exact; a
                // zero is exact under any count.
                let sixty_four = self.b.ins().iconst(types::I64, 64);
                let zero = self.b.ins().iconst(types::I64, 0);
                let negative = self.b.ins().icmp(IntCC::SignedLessThan, y, zero);
                self.fatal_if(negative, self.fatal_arith);
                let wide = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, y, sixty_four);
                let nonzero = self.b.ins().icmp(IntCC::NotEqual, x, zero);
                let lost_to_count = self.b.ins().band(wide, nonzero);
                self.fatal_if(lost_to_count, self.fatal_arith);
                let shifted = self.b.ins().ishl(x, y);
                let back = self.b.ins().sshr(shifted, y);
                let lost = self.b.ins().icmp(IntCC::NotEqual, back, x);
                self.fatal_if(lost, self.fatal_arith);
                shifted
            }
            ArithOp::Shr => {
                let zero = self.b.ins().iconst(types::I64, 0);
                let negative = self.b.ins().icmp(IntCC::SignedLessThan, y, zero);
                self.fatal_if(negative, self.fatal_arith);
                let top = self.b.ins().iconst(types::I64, 63);
                let amount = self.b.ins().umin(y, top);
                self.b.ins().sshr(x, amount)
            }
            ArithOp::And | ArithOp::Or => {
                return Err(internal("a boolean operation on integers"));
            }
        })
    }

    /// Arithmetic on `u64` values, which are unsigned 64-bit patterns: the exact
    /// result must be a `u64` (a carry, a borrow or a lost bit is a fatal
    /// status); the ring operations reduce at 64 bits instead.
    fn unsigned_arith(&mut self, op: ArithOp, x: Value, y: Value) -> Result<Value, PrintError> {
        let zero = self.b.ins().iconst(types::I64, 0);
        Ok(match op {
            ArithOp::Add => {
                let (value, carry) = self.b.ins().uadd_overflow(x, y);
                self.fatal_if(carry, self.fatal_arith);
                value
            }
            ArithOp::Sub => {
                let (value, borrow) = self.b.ins().usub_overflow(x, y);
                self.fatal_if(borrow, self.fatal_arith);
                value
            }
            ArithOp::Mul => {
                let (value, carry) = self.b.ins().umul_overflow(x, y);
                self.fatal_if(carry, self.fatal_arith);
                value
            }
            ArithOp::Div | ArithOp::Rem => {
                let by_zero = self.b.ins().icmp(IntCC::Equal, y, zero);
                self.fatal_if(by_zero, self.fatal_arith);
                if op == ArithOp::Div {
                    self.b.ins().udiv(x, y)
                } else {
                    self.b.ins().urem(x, y)
                }
            }
            ArithOp::Shl => {
                let sixty_four = self.b.ins().iconst(types::I64, 64);
                let wide = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, y, sixty_four);
                let nonzero = self.b.ins().icmp(IntCC::NotEqual, x, zero);
                let lost_to_count = self.b.ins().band(wide, nonzero);
                self.fatal_if(lost_to_count, self.fatal_arith);
                let shifted = self.b.ins().ishl(x, y);
                let back = self.b.ins().ushr(shifted, y);
                let lost = self.b.ins().icmp(IntCC::NotEqual, back, x);
                self.fatal_if(lost, self.fatal_arith);
                shifted
            }
            ArithOp::Shr => {
                let sixty_four = self.b.ins().iconst(types::I64, 64);
                let beyond = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, y, sixty_four);
                let amount = self.b.ins().select(beyond, zero, y);
                let shifted = self.b.ins().ushr(x, amount);
                self.b.ins().select(beyond, zero, shifted)
            }
            ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul => {
                self.integer_arith(op, x, y)?
            }
            ArithOp::WrapShl => self.wrap_shl(x, y, true),
            ArithOp::BitAnd => self.b.ins().band(x, y),
            ArithOp::BitOr => self.b.ins().bor(x, y),
            ArithOp::BitXor => self.b.ins().bxor(x, y),
            ArithOp::And | ArithOp::Or => {
                return Err(internal("a boolean operation on integers"));
            }
        })
    }

    /// Floor division and the matching remainder (the divisor's sign); a zero
    /// divisor is a fatal status.
    fn floor_divide(&mut self, quotient: bool, x: Value, y: Value) -> Value {
        let zero = self.b.ins().iconst(types::I64, 0);
        let one = self.b.ins().iconst(types::I64, 1);
        let minus_one = self.b.ins().iconst(types::I64, -1);
        let by_zero = self.b.ins().icmp(IntCC::Equal, y, zero);
        self.fatal_if(by_zero, self.fatal_arith);
        let is_minus_one = self.b.ins().icmp(IntCC::Equal, y, minus_one);
        let safe = self.b.ins().select(is_minus_one, one, y);
        let truncated = self.b.ins().sdiv(x, safe);
        let rest = self.b.ins().srem(x, safe);
        let signs = self.b.ins().bxor(rest, safe);
        let opposed = self.b.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let inexact = self.b.ins().icmp(IntCC::NotEqual, rest, zero);
        let adjust = self.b.ins().band(opposed, inexact);
        if quotient {
            let lowered = self.b.ins().isub(truncated, one);
            let floored = self.b.ins().select(adjust, lowered, truncated);
            // `x / -1` is `-x`, which leaves 64 bits only for the lowest word; any
            // other divisor never reads the negation.
            let (negated, overflow) = self.b.ins().ssub_overflow(zero, x);
            let lost = self.b.ins().band(is_minus_one, overflow);
            self.fatal_if(lost, self.fatal_arith);
            self.b.ins().select(is_minus_one, negated, floored)
        } else {
            let raised = self.b.ins().iadd(rest, safe);
            let floored = self.b.ins().select(adjust, raised, rest);
            self.b.ins().select(is_minus_one, zero, floored)
        }
    }

    fn bits_arith(
        &mut self,
        op: ArithOp,
        ty: ScalarType,
        x: Value,
        y: Value,
        rhs: ScalarType,
    ) -> Result<Value, PrintError> {
        let count_is_bits = is_bits(rhs);
        let width = i64::from(bits_width(ty).unwrap_or(64));
        Ok(match op {
            ArithOp::BitAnd if count_is_bits => self.b.ins().band(x, y),
            ArithOp::BitOr if count_is_bits => self.b.ins().bor(x, y),
            ArithOp::BitXor if count_is_bits => self.b.ins().bxor(x, y),
            ArithOp::Shl | ArithOp::Shr if !count_is_bits => {
                // A shift by the width or more gives zeros; a negative count
                // is a fatal status.
                let zero = self.b.ins().iconst(types::I64, 0);
                if !is_u64(rhs) {
                    let negative = self.b.ins().icmp(IntCC::SignedLessThan, y, zero);
                    self.fatal_if(negative, self.fatal_arith);
                }
                let limit = self.b.ins().iconst(types::I64, width);
                let beyond = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, y, limit);
                let amount = self.b.ins().select(beyond, zero, y);
                let shifted = if op == ArithOp::Shl {
                    let moved = self.b.ins().ishl(x, amount);
                    mask_bits(self, moved, ty)
                } else {
                    self.b.ins().ushr(x, amount)
                };
                self.b.ins().select(beyond, zero, shifted)
            }
            other => return Err(not_yet(format!("raw bits {}", other.name()))),
        })
    }

    /// `a && b` and `a || b`: the right operand is evaluated only when the
    /// left does not decide.
    fn short_circuit(&mut self, a: &Expr, b: &Expr, and: bool) -> Result<Val, PrintError> {
        let left = self.expr(a)?;
        let right_block = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, types::I8);
        let decided = left.one();
        let (taken, other) = if and {
            (right_block, merge)
        } else {
            (merge, right_block)
        };
        // `and`: a true left continues, a false left is the result.
        // `or`: a true left is the result, a false left continues.
        let args = [cranelift_codegen::ir::BlockArg::Value(decided)];
        if and {
            self.b.ins().brif(decided, taken, &[], other, &args);
        } else {
            self.b.ins().brif(decided, taken, &args, other, &[]);
        }
        self.b.switch_to_block(right_block);
        let right = self.expr(b)?;
        let result = [cranelift_codegen::ir::BlockArg::Value(right.one())];
        self.b.ins().jump(merge, &result);
        self.b.switch_to_block(merge);
        let value = self.b.block_params(merge)[0];
        Ok(Val::boolean(value))
    }

    fn select(&mut self, cond: &Expr, then: &Expr, otherwise: &Expr) -> Result<Val, PrintError> {
        let cond = self.expr(cond)?;
        let then_block = self.b.create_block();
        let else_block = self.b.create_block();
        let merge = self.b.create_block();
        self.b
            .ins()
            .brif(cond.one(), then_block, &[], else_block, &[]);
        self.b.switch_to_block(then_block);
        let first = self.expr(then)?;
        for part in &first.parts {
            let ty = self.b.func.dfg.value_type(*part);
            self.b.append_block_param(merge, ty);
        }
        let args: Vec<_> = first
            .parts
            .iter()
            .map(|v| cranelift_codegen::ir::BlockArg::Value(*v))
            .collect();
        self.b.ins().jump(merge, &args);
        self.b.switch_to_block(else_block);
        let second = self.expr(otherwise)?;
        let args: Vec<_> = second
            .parts
            .iter()
            .map(|v| cranelift_codegen::ir::BlockArg::Value(*v))
            .collect();
        self.b.ins().jump(merge, &args);
        self.b.switch_to_block(merge);
        let parts: Vec<_> = self.b.block_params(merge).to_vec();
        let joined_word = self.word(first.one()).join(self.word(second.one()));
        if joined_word == Word::Mixed {
            return Err(not_yet(
                "a selection joining an unsigned word with a signed word",
            ));
        }
        let mut joined = Vec::with_capacity(parts.len());
        for ((part, a), b) in parts.iter().zip(&first.parts).zip(&second.parts) {
            joined.push(self.mark(*part, self.word(*a).join(self.word(*b))));
        }
        let parts = joined;
        Ok(Val {
            ty: first.ty,
            parts,
        })
    }

    fn compare(&mut self, op: CompareOp, a: &Val, b: &Val) -> Result<Val, PrintError> {
        let (Some(ty), Some(_)) = (a.scalar_type(), b.scalar_type()) else {
            return Err(internal("a comparison of values that are not scalars"));
        };
        let (x, y) = (a.one(), b.one());
        let (wa, wb) = (self.word(x), self.word(y));
        let value = if ty.is_float() {
            let cc = match op {
                CompareOp::Eq => FloatCC::Equal,
                CompareOp::Ne => FloatCC::NotEqual,
                CompareOp::Lt => FloatCC::LessThan,
                CompareOp::Le => FloatCC::LessThanOrEqual,
                CompareOp::Gt => FloatCC::GreaterThan,
                CompareOp::Ge => FloatCC::GreaterThanOrEqual,
            };
            self.b.ins().fcmp(cc, x, y)
        } else {
            let other = b.scalar_type().unwrap_or(ty);
            // Each operand is read by its own interpretation: an unsigned word
            // (a `u64`, or the exact product of loaded `u32` operands) is
            // widened without a sign; anything else is a signed word.
            let (unsigned_a, unsigned_b) = (
                is_u64(ty) || wa == Word::Unsigned,
                is_u64(other) || wb == Word::Unsigned,
            );
            if unsigned_a != unsigned_b && is_integer(ty) && is_integer(other) {
                return Ok(Val::boolean(self.mixed_compare(op, x, unsigned_a, y)));
            }
            let unsigned = is_bits(ty) || unsigned_a;
            let cc = match (op, unsigned) {
                (CompareOp::Eq, _) => IntCC::Equal,
                (CompareOp::Ne, _) => IntCC::NotEqual,
                (CompareOp::Lt, false) => IntCC::SignedLessThan,
                (CompareOp::Le, false) => IntCC::SignedLessThanOrEqual,
                (CompareOp::Gt, false) => IntCC::SignedGreaterThan,
                (CompareOp::Ge, false) => IntCC::SignedGreaterThanOrEqual,
                (CompareOp::Lt, true) => IntCC::UnsignedLessThan,
                (CompareOp::Le, true) => IntCC::UnsignedLessThanOrEqual,
                (CompareOp::Gt, true) => IntCC::UnsignedGreaterThan,
                (CompareOp::Ge, true) => IntCC::UnsignedGreaterThanOrEqual,
            };
            self.b.ins().icmp(cc, x, y)
        };
        Ok(Val::boolean(value))
    }

    /// A comparison of a `u64` with another integer type: both are widened to
    /// 128 bits by their own signedness, so the comparison is exact.
    pub(super) fn mixed_compare(
        &mut self,
        op: CompareOp,
        x: Value,
        x_unsigned: bool,
        y: Value,
    ) -> Value {
        let (x, y) = if x_unsigned {
            (
                self.b.ins().uextend(types::I128, x),
                self.b.ins().sextend(types::I128, y),
            )
        } else {
            (
                self.b.ins().sextend(types::I128, x),
                self.b.ins().uextend(types::I128, y),
            )
        };
        let cc = match op {
            CompareOp::Eq => IntCC::Equal,
            CompareOp::Ne => IntCC::NotEqual,
            CompareOp::Lt => IntCC::SignedLessThan,
            CompareOp::Le => IntCC::SignedLessThanOrEqual,
            CompareOp::Gt => IntCC::SignedGreaterThan,
            CompareOp::Ge => IntCC::SignedGreaterThanOrEqual,
        };
        self.b.ins().icmp(cc, x, y)
    }

    /// `ThreadId`, `GroupId` and `GroupSize`: the chunk's linear lane position
    /// unlinearized by the 3D workgroup and grid shapes (matching the oracle).
    fn lane_id(&mut self, axis: Axis, which: LaneId) -> Val {
        let idx = match axis {
            Axis::X => 0,
            Axis::Y => 1,
            Axis::Z => 2,
        };
        let value = match which {
            LaneId::Size => self.workgroup_shape[idx],
            LaneId::Thread => {
                let position = self.b.use_var(self.position);
                let linear = self.b.ins().urem(position, self.workgroup_total);
                match axis {
                    Axis::X => self.b.ins().urem(linear, self.workgroup_shape[0]),
                    Axis::Y => {
                        let q = self.b.ins().udiv(linear, self.workgroup_shape[0]);
                        self.b.ins().urem(q, self.workgroup_shape[1])
                    }
                    Axis::Z => {
                        let xy = self
                            .b
                            .ins()
                            .imul(self.workgroup_shape[0], self.workgroup_shape[1]);
                        self.b.ins().udiv(linear, xy)
                    }
                }
            }
            LaneId::Group => {
                let position = self.b.use_var(self.position);
                let linear = self.b.ins().udiv(position, self.workgroup_total);
                match axis {
                    Axis::X => self.b.ins().urem(linear, self.grid_shape[0]),
                    Axis::Y => {
                        let q = self.b.ins().udiv(linear, self.grid_shape[0]);
                        self.b.ins().urem(q, self.grid_shape[1])
                    }
                    Axis::Z => {
                        let xy = self.b.ins().imul(self.grid_shape[0], self.grid_shape[1]);
                        self.b.ins().udiv(linear, xy)
                    }
                }
            }
        };
        Val::int(ScalarType::U32, self.mark(value, Word::Narrow))
    }

    /// A `Size` as an unsigned 64-bit value.
    pub fn size(&mut self, size: &Size) -> Result<Value, PrintError> {
        Ok(match size {
            Size::Literal(value) => self.b.ins().iconst(types::I64, value.cast_signed()),
            Size::Extent { buffer, axis } => {
                *self.extents.get(&(buffer.clone(), *axis)).ok_or_else(|| {
                    internal(format!(
                        "a size that reads extent {buffer}.{axis}, which the kernel does not declare"
                    ))
                })?
            }
            Size::Add(a, b) => {
                let (a, b) = (self.size(a)?, self.size(b)?);
                self.b.ins().iadd(a, b)
            }
            Size::Sub(a, b) => {
                let (a, b) = (self.size(a)?, self.size(b)?);
                self.b.ins().isub(a, b)
            }
            Size::Mul(a, b) => {
                let (a, b) = (self.size(a)?, self.size(b)?);
                self.b.ins().imul(a, b)
            }
            Size::DivCeil(a, b) => {
                let (a, b) = (self.size(a)?, self.size(b)?);
                let divisor = self.nonzero(b);
                let one = self.b.ins().iconst(types::I64, 1);
                let sum = self.b.ins().iadd(a, divisor);
                let less = self.b.ins().isub(sum, one);
                self.b.ins().udiv(less, divisor)
            }
            Size::RoundDown { value, multiple } => {
                let (value, multiple) = (self.size(value)?, self.size(multiple)?);
                let multiple = self.nonzero(multiple);
                let quotient = self.b.ins().udiv(value, multiple);
                self.b.ins().imul(quotient, multiple)
            }
            Size::Min(a, b) => {
                let (a, b) = (self.size(a)?, self.size(b)?);
                self.b.ins().umin(a, b)
            }
            Size::Max(a, b) => {
                let (a, b) = (self.size(a)?, self.size(b)?);
                self.b.ins().umax(a, b)
            }
        })
    }

    /// `divisor`, or a fatal arithmetic status when it is zero.
    fn nonzero(&mut self, divisor: Value) -> Value {
        let zero = self.b.ins().iconst(types::I64, 0);
        let empty = self.b.ins().icmp(IntCC::Equal, divisor, zero);
        self.fatal_if(empty, self.fatal_arith);
        divisor
    }

    /// `x` coerced to the stored type of a mutable local (integers share a
    /// carrier; a float may change precision).
    pub fn coerce(&mut self, value: Val, to: &Type) -> Result<Val, PrintError> {
        if value.ty == *to {
            return Ok(value);
        }
        match (&value.ty, to) {
            (Type::Scalar(from), Type::Scalar(target))
                if is_integer(*from) && is_integer(*target) =>
            {
                // A `u64` pattern and a signed word share bits only below 2^63.
                let landed = if is_u64(*from) != is_u64(*target) {
                    let zero = self.b.ins().iconst(types::I64, 0);
                    let negative = self.b.ins().icmp(IntCC::SignedLessThan, value.one(), zero);
                    self.fatal_if(negative, self.fatal_arith);
                    value.one()
                } else {
                    value.one()
                };
                Ok(Val::int(*target, landed))
            }
            (Type::Scalar(from), Type::Scalar(target)) if from.is_float() && target.is_float() => {
                let landed = self.float_as(value.one(), *from, *target);
                Ok(Val::scalar(*target, landed))
            }
            (Type::Vector { elem: from, width }, Type::Vector { elem: target, .. })
                if from.is_float() && target.is_float() =>
            {
                // A packed `f32x4` and a carrier-per-lane vector do not share a
                // carrier count, so repack across the boundary.
                let parts = match (is_packed_vector(&value.ty), is_packed_vector(to)) {
                    (false, false) => value
                        .parts
                        .iter()
                        .map(|part| self.float_as(*part, *from, *target))
                        .collect(),
                    (true, false) => {
                        let mut parts = Vec::with_capacity(width.lanes() as usize);
                        for lane in 0..width.lanes() {
                            let lane = u8::try_from(lane).expect("a lane index below four");
                            let part = self.vector_lane(&value, lane)?;
                            parts.push(self.float_as(part.one(), *from, *target));
                        }
                        parts
                    }
                    (false, true) => {
                        let lanes = value
                            .parts
                            .iter()
                            .map(|part| self.float_as(*part, *from, *target))
                            .collect();
                        return Ok(self.from_lanes(to.clone(), lanes));
                    }
                    (true, true) => value.parts,
                };
                Ok(Val {
                    ty: to.clone(),
                    parts,
                })
            }
            (Type::Vector { elem: from, .. }, Type::Vector { elem: target, .. })
                if is_integer(*from) && is_integer(*target) =>
            {
                Ok(Val {
                    ty: to.clone(),
                    parts: value.parts,
                })
            }
            _ => Err(not_yet(format!("an assignment of {} to {to}", value.ty))),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneId {
    Thread,
    Group,
    Size,
}

/// Whether `op` is a ring operation (reduced at 64 bits, never faulting).
fn wrapping_op(op: ArithOp) -> bool {
    matches!(
        op,
        ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul | ArithOp::WrapShl
    )
}

/// The exact operations that report a 64-bit overflow.
#[derive(Clone, Copy)]
pub enum Overflow {
    Add,
    Sub,
    Mul,
}
