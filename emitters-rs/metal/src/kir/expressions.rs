//! Expressions for the MSL KIR printer.

use super::numbers::Typed;
use super::*;
use radix_kir::ir::{StorePolicyKind, WordOp};

// Only already-evaluated variables can be shared by the two comparisons.
fn i32_range_fault(expr: &Expr) -> Option<VarId> {
    let Expr::Arith(ArithOp::Or, low, high) = expr else {
        return None;
    };
    let Expr::Compare(CompareOp::Lt, value, min) = low.as_ref() else {
        return None;
    };
    let Expr::Compare(CompareOp::Gt, same, max) = high.as_ref() else {
        return None;
    };
    let Expr::Var(var) = value.as_ref() else {
        return None;
    };
    if same.as_ref() != value.as_ref()
        || !matches!(min.as_ref(), Expr::Const(Constant::Int { ty: ScalarType::I64, value }) if *value == i128::from(i32::MIN))
        || !matches!(max.as_ref(), Expr::Const(Constant::Int { ty: ScalarType::I64, value }) if *value == i128::from(i32::MAX))
    {
        return None;
    }
    Some(*var)
}
// A literal count, optionally widened by lane lowering.
pub(super) fn immediate_count(expr: &Expr) -> Option<i128> {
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
pub(super) fn masked_word_shift(expr: &Expr) -> Option<(&Expr, i128)> {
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

// Recognize the hardware global lane, permitting only wide integer casts.
fn wide_lane_casts(mut expr: &Expr) -> &Expr {
    while let Expr::Convert {
        value,
        to: ScalarType::I64 | ScalarType::U64,
        policy: StorePolicy::Plain,
        ..
    } = expr
    {
        expr = value;
    }
    expr
}

fn global_lane(a: &Expr, b: &Expr) -> Option<Axis> {
    let Expr::ThreadId(axis) = wide_lane_casts(b) else {
        return None;
    };
    let Expr::Arith(ArithOp::Mul, group, size) = wide_lane_casts(a) else {
        return None;
    };
    if matches!(wide_lane_casts(group), Expr::GroupId(x) if x == axis)
        && matches!(wide_lane_casts(size), Expr::GroupSize(x) if x == axis)
    {
        Some(*axis)
    } else {
        None
    }
}

impl KernelPrinter<'_> {
    /// Whether all leaves of a wide bitwise expression are u32 words.
    pub(super) fn is_word_bitwise(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Var(var) => self.widened_words.contains(var),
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
                self.is_word_bitwise(a) && self.is_word_bitwise(b)
            }
            Expr::Arith(ArithOp::Shr, value, count) => {
                immediate_count(count).is_some_and(|count| count < 32)
                    && self.is_word_bitwise(value)
            }
            _ => false,
        }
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
            Expr::Var(var) => self.var_types.get(var) == Some(&Ty::U32),
            Expr::PackedLoad { .. } | Expr::FloatToBits { .. } => true,
            Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. } => true,
            Expr::FieldOf { param, field } => {
                self.records
                    .get(param)
                    .and_then(|(_, record)| record.fields.iter().find(|f| &f.name == field))
                    .and_then(|f| Ty::of_type(&f.ty).ok())
                    .and_then(|ty| ty.value().ok())
                    == Some(Ty::U32)
            }
            Expr::Extract { vector, lane } => match vector.as_ref() {
                Expr::RangeOf(_) => true,
                Expr::Var(var) => self.wide_vars.get(var).is_some_and(|(ty, lanes)| *ty == Ty::U32 && u32::from(*lane) < *lanes),
                Expr::FieldOf { param, field } => self.records.get(param)
                    .and_then(|(_, record)| record.fields.iter().find(|f| &f.name == field))
                    .is_some_and(|f| matches!(f.ty, Type::Vector { elem: ScalarType::U32, width } if u32::from(*lane) < width.lanes())),
                _ => false,
            },
            Expr::ScalarOf(name) => self.scalars.get(name).is_some_and(|(_, ty)| *ty == Ty::U32),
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

    pub(super) fn word_bitwise(&mut self, expr: &Expr) -> Result<String, PrintError> {
        match expr {
            Expr::Var(var) if self.widened_words.contains(var) => Ok(format!("v{}", var.0)),
            Expr::Convert { value, .. } => {
                let (value, ty) = self.expr(value)?;
                if ty != Ty::U32 {
                    return Err(internal("expected a u32 word"));
                }
                Ok(value)
            }
            Expr::Const(Constant::Int { value, .. }) => Ok(format!("{value}u")),
            Expr::Arith(ArithOp::Shr, value, count) => {
                let count = immediate_count(count)
                    .ok_or_else(|| internal("expected an immediate shift"))?;
                let value = self.word_bitwise(value)?;
                Ok(format!("({value} >> {count})"))
            }
            Expr::Arith(op @ (ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor), a, b) => {
                let a = self.word_bitwise(a)?;
                let b = self.word_bitwise(b)?;
                let op = match op {
                    ArithOp::BitAnd => "&",
                    ArithOp::BitOr => "|",
                    _ => "^",
                };
                Ok(format!("({a} {op} {b})"))
            }
            _ => Err(internal("not a word-backed bitwise expression")),
        }
    }

    pub(super) fn convert_value(
        &mut self,
        (value, from): Typed,
        target: Ty,
        policy: StorePolicy,
        rounding: Rounding,
    ) -> Result<Typed, PrintError> {
        if matches!((from, target), (Ty::F32, Ty::F16) | (Ty::F16, Ty::F32))
            && policy == StorePolicy::Plain
            && rounding == Rounding::NearestEven
        {
            return Ok((format!("{}({value})", target.msl()), target));
        }
        let to = target.value()?;
        // A plain or wrapping conversion to a 32-bit integer reduces
        // the exact value: arithmetic under it runs at 32 bits.
        if !from.is_number() || !to.is_number() {
            return Err(not_yet("a conversion to or from bool"));
        }
        if from.is_integer() && to.is_integer() {
            return self.convert_integer((value, from), to);
        }
        if from == Ty::F32
            && to.is_integer()
            && policy.kind() == StorePolicyKind::Saturating
            && policy.bounds().is_none()
        {
            return self.saturating_float_to_integer(value, to);
        }
        // Plain float-to-word conversion carries an in-range precondition in KIR.
        if from == Ty::F32
            && to == Ty::I32
            && policy == StorePolicy::Plain
            && rounding == Rounding::TowardZero
        {
            return Ok((format!("int({value})"), to));
        }
        if policy.kind() != StorePolicyKind::Plain {
            return Err(not_yet(format!(
                "convert with the {} policy",
                policy.name()
            )));
        }
        if rounding != Rounding::NearestEven {
            return Err(not_yet("convert with toward-zero rounding"));
        }
        if from == to {
            return Ok((value, to));
        }
        if from == Ty::F32 && to.is_integer() {
            return Err(not_yet("a float to integer conversion"));
        }
        Ok((format!("(({}){value})", to.msl()), to))
    }

    /// Low word of a ring operation; each operand may be reduced first.
    pub(super) fn reduced_ring_word(&mut self, expr: &Expr) -> Result<Option<String>, PrintError> {
        let Expr::Arith(op @ (ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul), a, b) = expr
        else {
            return Ok(None);
        };
        let a = self.low_shift_word(a)?;
        let b = self.low_shift_word(b)?;
        let symbol = match op {
            ArithOp::WrapAdd => "+",
            ArithOp::WrapSub => "-",
            _ => "*",
        };
        Ok(Some(format!("({a} {symbol} {b})")))
    }

    fn low_shift_word(&mut self, value: &Expr) -> Result<String, PrintError> {
        if self.is_word_bitwise(value) {
            return self.word_bitwise(value);
        }
        let (value, ty) = if let Expr::Convert {
            value: inner,
            to: to @ (ScalarType::U64 | ScalarType::I64),
            policy: StorePolicy::Plain,
            rounding,
        } = value
        {
            let inner = self.expr(inner)?;
            if inner.1.is_integer() {
                inner
            } else {
                self.convert_value(inner, Ty::of_scalar(*to)?, StorePolicy::Plain, *rounding)?
            }
        } else {
            self.expr(value)?
        };
        if !ty.is_integer() {
            return Err(not_yet("a shift of this type"));
        }
        Ok(format!("(uint){value}"))
    }

    pub(super) fn masked_shift_word(
        &mut self,
        value: &Expr,
        count: i128,
    ) -> Result<String, PrintError> {
        let word = self.low_shift_word(value)?;
        Ok(format!("({word} << {count})"))
    }

    /// Print an expression: its MSL text and type.
    pub(super) fn expr(&mut self, expr: &Expr) -> Result<(String, Ty), PrintError> {
        if let Some((value, count)) = masked_word_shift(expr) {
            let word = self.masked_shift_word(value, count)?;
            return Ok((format!("((ulong){word})"), Ty::U64));
        }
        if let Some(var) = i32_range_fault(expr)
            && self.var_ty(var)? == Ty::I64
        {
            let (value, _) = self.expr(&Expr::Var(var))?;
            return Ok((
                format!("((((ulong)({value}) + 0x80000000ul) >> 32u) != 0ul)"),
                Ty::Bool,
            ));
        }
        match expr {
            Expr::Const(constant) => Self::constant(constant),
            Expr::Var(var) if self.widened_words.contains(var) => {
                let ty = self.var_ty(*var)?;
                Ok((format!("(({})v{})", ty.msl(), var.0), ty))
            }
            Expr::Var(var) => Ok((format!("v{}", var.0), self.var_ty(*var)?)),
            Expr::ScalarOf(name) => {
                let (msl, ty) = self
                    .scalars
                    .get(name)
                    .cloned()
                    .ok_or_else(|| internal(format!("scalar `{name}` is not a parameter")))?;
                let index = self
                    .scalars
                    .keys()
                    .position(|key| key == name)
                    .ok_or_else(|| internal(format!("scalar `{name}` is not a parameter")))?;
                let local = format!("kir_stage_scalar_{index}");
                let declaration = format!("const {} {local} = {msl};", ty.msl());
                if !self.kernel_scope.contains(&declaration) {
                    self.kernel_scope.push(declaration);
                }
                Ok((local, ty))
            }
            Expr::FieldOf { param, field } => {
                let (msl, record) = self
                    .records
                    .get(param)
                    .ok_or_else(|| internal(format!("record `{param}` is not a parameter")))?;
                let field = record
                    .fields
                    .iter()
                    .find(|f| &f.name == field)
                    .ok_or_else(|| internal(format!("record `{param}` has no field `{field}`")))?;
                let ty = Ty::of_type(&field.ty)?.value()?;
                Ok((
                    format!(
                        "(*reinterpret_cast<constant {}*>({msl} + {}))",
                        ty.msl(),
                        field.offset
                    ),
                    ty,
                ))
            }
            Expr::Unary(op, a) => {
                let (a, ty) = self.expr(a)?;
                match (op, ty) {
                    (UnaryOp::Neg, Ty::F32 | Ty::I64) => Ok((format!("(-{a})"), ty)),
                    // Negating the lowest 32-bit value is not a 32-bit value.
                    (UnaryOp::Neg, Ty::I8 | Ty::I16 | Ty::I32 | Ty::U8 | Ty::U16 | Ty::U32) => {
                        Ok((format!("(-(long){a})"), Ty::I64))
                    }
                    (UnaryOp::Not, Ty::Bool) => Ok((format!("(!{a})"), Ty::Bool)),
                    (UnaryOp::BitNot, _) => Err(not_yet("bitnot (raw-bits types)")),
                    (op, _) => Err(not_yet(format!("{} of this type", op.name()))),
                }
            }
            Expr::Arith(ArithOp::Div, a, b)
                if self.tier == KernelTier::Default
                    && matches!((&**a, &**b),
                        (Expr::Math { func: MathFn::Sin, args: sin },
                         Expr::Math { func: MathFn::Cos, args: cos })
                        if sin.len() == 1 && sin == cos && matches!(sin[0], Expr::Var(_))) =>
            {
                let Expr::Math { args, .. } = &**a else {
                    return Err(internal("expected sine expression"));
                };
                let (x, ty) = self.expr(&args[0])?;
                if ty != Ty::F32 {
                    return Err(internal("sincos of anything but f32"));
                }
                self.helpers.insert(Helper::SinCosDiv);
                Ok((format!("kir_math_sincos_div({x})"), Ty::F32))
            }
            Expr::Arith(op @ (ArithOp::Div | ArithOp::Rem), a, b) => {
                let nonnegative = self.facts.range(a).0.is_some_and(|lo| lo >= 0);
                let b_range = self.facts.range(b);
                let positive = b_range.0.is_some_and(|lo| lo >= 1);
                let power = match b_range {
                    (Some(lo), Some(hi)) if lo == hi => {
                        u64::try_from(lo).ok().filter(|n| n.is_power_of_two())
                    }
                    _ => None,
                };
                let a = self.expr(a)?;
                let b_proven = self.facts.proven_nonzero(b);
                let b = self.expr(b)?;
                if a.1.is_integer() && b.1.is_integer() {
                    let (a, b, ty) = Self::unify_integers(a, b, "integer division")?;
                    // The exact quotient and remainder floor (the divisor's
                    // sign). A zero divisor is a fault in KIR: the lane
                    // lowering writes it ahead of the division, so the printed
                    // division is only kept defined (`0`).
                    let div = *op == ArithOp::Div;
                    return match ty {
                        Ty::I64 | Ty::I32 if nonnegative && positive => {
                            let unsigned = if ty == Ty::I32 { "uint" } else { "ulong" };
                            let result = if ty == Ty::I32 && !div {
                                Ty::I32
                            } else {
                                Ty::I64
                            };
                            let expression = if let Some(power) = power {
                                if div {
                                    format!("(({unsigned}){a} >> {}u)", power.trailing_zeros())
                                } else {
                                    format!("(({unsigned}){a} & {unsigned}({}))", power - 1)
                                }
                            } else {
                                let symbol = if div { "/" } else { "%" };
                                format!("(({unsigned}){a} {symbol} ({unsigned}){b})")
                            };
                            Ok((format!("({}){expression}", result.msl()), result))
                        }
                        Ty::I64 | Ty::I32 => {
                            let helper = match (ty, div) {
                                (Ty::I32, true) => Helper::FloorDiv32,
                                (Ty::I32, false) => Helper::FloorRem32,
                                (_, true) => Helper::FloorDiv,
                                (_, false) => Helper::FloorRem,
                            };
                            self.helpers.insert(helper);
                            let result = if ty == Ty::I32 && !div {
                                Ty::I32
                            } else {
                                Ty::I64
                            };
                            Ok((format!("{}({a}, {b})", helper.symbol()), result))
                        }
                        Ty::U32 | Ty::U64 if b_proven => {
                            if let Some(power) = power {
                                let expression = if div {
                                    format!("({a} >> {}u)", power.trailing_zeros())
                                } else {
                                    format!("({a} & {}({}))", ty.msl(), power - 1)
                                };
                                Ok((expression, ty))
                            } else {
                                let symbol = if div { "/" } else { "%" };
                                Ok((format!("({a} {symbol} {b})"), ty))
                            }
                        }
                        Ty::U32 | Ty::U64 => {
                            self.helpers.insert(if div {
                                Helper::UnsignedDiv
                            } else {
                                Helper::UnsignedRem
                            });
                            let name = if div { "kir_udiv" } else { "kir_urem" };
                            let call = format!("{name}((ulong){a}, (ulong){b})");
                            if ty == Ty::U32 {
                                Ok((format!("(uint){call}"), Ty::U32))
                            } else {
                                Ok((call, Ty::U64))
                            }
                        }
                        _ => Err(not_yet(format!("integer {} of {}", op.name(), ty.name()))),
                    };
                }
                if a.1 != Ty::F32 || b.1 != Ty::F32 || *op != ArithOp::Div {
                    return Err(not_yet(format!("{} of this type", op.name())));
                }
                if self.tier == KernelTier::Default {
                    Ok((format!("({} / {})", a.0, b.0), Ty::F32))
                } else {
                    Ok((format!("fast::divide({}, {})", a.0, b.0), Ty::F32))
                }
            }
            Expr::Arith(ArithOp::Shr, a, b) if immediate_count(b).is_some() => {
                let Some(count) = immediate_count(b) else {
                    return Err(internal("missing immediate shift count"));
                };
                if count < 32
                    && let Expr::Var(var) = a.as_ref()
                    && self.widened_words.contains(var)
                {
                    let ty = self.var_ty(*var)?;
                    return Ok((format!("(({})(v{} >> {count}))", ty.msl(), var.0), ty));
                }
                let narrow = self.facts.proven_in(a, 0, i128::from(u32::MAX));
                let a = if count < 32
                    && let Expr::Convert {
                        value: inner,
                        to: to @ (ScalarType::U64 | ScalarType::I64),
                        policy: StorePolicy::Plain,
                        rounding,
                    } = a.as_ref()
                {
                    let word = self.expr(inner)?;
                    let carrier = Ty::of_scalar(*to)?;
                    if word.1 == Ty::U32 {
                        return Ok((
                            format!("(({})({} >> {count}))", carrier.msl(), word.0),
                            carrier,
                        ));
                    }
                    self.convert_value(word, carrier, StorePolicy::Plain, *rounding)?
                } else {
                    self.expr(a)?
                };
                if matches!(a.1, Ty::I32 | Ty::U32) && count < 32 {
                    return Ok((format!("({} >> {count})", a.0), a.1));
                }
                if matches!(a.1, Ty::I64 | Ty::U64) && narrow && count < 32 {
                    return Ok((format!("(({})((uint){} >> {count}))", a.1.msl(), a.0), a.1));
                }
                if matches!(a.1, Ty::I64 | Ty::U64) {
                    return Ok((format!("({} >> {count})", a.0), a.1));
                }
                let b = self.expr(b)?;
                self.arith(ArithOp::Shr, a, b)
            }
            Expr::Arith(ArithOp::WrapShl, a, b) if immediate_count(b).is_some() => {
                let Some(count) = immediate_count(b) else {
                    return Err(internal("missing immediate shift count"));
                };
                let (value, ty) = self.expr(a)?;
                if !ty.is_integer() {
                    return Err(not_yet("a shift of this type"));
                }
                let ty = if matches!(ty, Ty::I64 | Ty::U64) {
                    ty
                } else {
                    Ty::I64
                };
                Ok((format!("(({})((ulong){value} << {count}))", ty.msl()), ty))
            }
            Expr::Arith(ArithOp::Add, a, b)
                if global_lane(a, b).is_some()
                    && self.facts.proven_in(a, 0, i128::from(i64::MAX))
                    && self.facts.proven_in(expr, 0, i128::from(i64::MAX)) =>
            {
                let axis = global_lane(a, b).ok_or_else(|| internal("missing lane axis"))?;
                let (left, ty) = self.expr(a)?;
                let (right, other_ty) = self.expr(b)?;
                if ty != other_ty || !matches!(ty, Ty::I64 | Ty::U64) {
                    return self.arith(ArithOp::Add, (left, ty), (right, other_ty));
                }
                let axis = axis_name(axis);
                let declaration = format!(
                    "const ulong kir_global_lane_{axis} = (ulong)kir_gid.{axis} * (ulong)kir_gsz.{axis} + (ulong)kir_tid.{axis};"
                );
                if !self.kernel_scope.contains(&declaration) {
                    self.kernel_scope.push(declaration);
                }
                Ok((format!("(({})kir_global_lane_{axis})", ty.msl()), ty))
            }
            Expr::Arith(op @ (ArithOp::Add | ArithOp::Mul), a, b)
                if self.facts.proven_in(a, 0, i128::from(u32::MAX))
                    && self.facts.proven_in(b, 0, i128::from(u32::MAX))
                    && self.facts.proven_in(expr, 0, i128::from(u32::MAX)) =>
            {
                let (left, left_ty) = self.expr(a)?;
                let (right, right_ty) = self.expr(b)?;
                // Keep the legalized expression's carrier: only the operation
                // itself is narrowed, after proving all three ranges.
                if left_ty == right_ty && matches!(left_ty, Ty::I64 | Ty::U64) {
                    let symbol = if *op == ArithOp::Add { "+" } else { "*" };
                    Ok((
                        format!("(({})((uint){left} {symbol} (uint){right}))", left_ty.msl()),
                        left_ty,
                    ))
                } else {
                    self.arith(*op, (left, left_ty), (right, right_ty))
                }
            }
            Expr::Arith(op, a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                self.arith(*op, a, b)
            }
            Expr::Fma(a, b, c) => {
                let (a, a_ty) = self.expr(a)?;
                let (b, b_ty) = self.expr(b)?;
                let (c, c_ty) = self.expr(c)?;
                if a_ty == Ty::F16 && b_ty == Ty::F16 && c_ty == Ty::F16 {
                    return Ok((format!("fma({a}, {b}, {c})"), Ty::F16));
                }
                if a_ty != Ty::F32 || b_ty != Ty::F32 || c_ty != Ty::F32 {
                    return Err(internal("fma of anything but f32 or f16"));
                }
                Ok((format!("fma({a}, {b}, {c})"), Ty::F32))
            }
            Expr::Compare(op, a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if a.1.is_integer() && b.1.is_integer() && (a.1 == Ty::U64) != (b.1 == Ty::U64) {
                    return Ok(Self::compare_u64_mixed(*op, a, b));
                }
                let (a, b, a_ty) = if a.1.is_integer() && b.1.is_integer() {
                    Self::unify_integers(a, b, "a comparison")?
                } else if a.1 == b.1 {
                    (a.0, b.0, a.1)
                } else {
                    return Err(internal(format!(
                        "a comparison between different types {} and {}",
                        a.1.name(),
                        b.1.name(),
                    )));
                };
                if a_ty == Ty::Bool && !matches!(op, CompareOp::Eq | CompareOp::Ne) {
                    return Err(not_yet("an ordering comparison of bools"));
                }
                Ok((format!("({a} {} {b})", op.symbol()), Ty::Bool))
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                let minmax_op = match cond.as_ref() {
                    Expr::Compare(
                        op @ (CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge),
                        a,
                        b,
                    ) if (a == then && b == otherwise) || (a == otherwise && b == then) => {
                        Some((*op, a == then))
                    }
                    _ => None,
                };
                let narrow_words = self.word_induction
                    && matches!(
                        (then.as_ref(), otherwise.as_ref()),
                        (Expr::Var(_), Expr::Var(_))
                    )
                    && self
                        .facts
                        .proven_in(then, i128::from(i32::MIN), i128::from(i32::MAX))
                    && self
                        .facts
                        .proven_in(otherwise, i128::from(i32::MIN), i128::from(i32::MAX));
                // Only speculate the total saturating floor conversion and a
                // literal or already-evaluated fallback.
                let narrow_floor = |value: &Expr| {
                    matches!(value, Expr::Convert {
                    value, to: ScalarType::I32, policy: StorePolicy::Saturating, ..
                } if matches!(value.as_ref(), Expr::Math { func: MathFn::Floor, args }
                    if matches!(args.as_slice(), [Expr::Var(_)])))
                };
                let word_fallback = matches!(
                    otherwise.as_ref(),
                    Expr::Const(Constant::Int {
                        ty: ScalarType::I32,
                        ..
                    }) | Expr::Var(_)
                ) || matches!(otherwise.as_ref(), Expr::Convert {
                        value, to: ScalarType::I32, policy: StorePolicy::Plain, ..
                    } if matches!(value.as_ref(), Expr::Var(_)));
                let recovered_i32 = narrow_floor(then) && word_fallback;
                let recovered_wide = matches!(then.as_ref(), Expr::Convert {
                    value, to: ScalarType::I64, policy: StorePolicy::Plain, ..
                } if narrow_floor(value))
                    && matches!(
                        otherwise.as_ref(),
                        Expr::Var(_) | Expr::Const(Constant::Int { .. })
                    );
                let (cond, cond_ty) = self.expr(cond)?;
                let then = self.expr(then)?;
                let otherwise = self.expr(otherwise)?;
                let (then, otherwise, ty) = if then.1.is_integer() && otherwise.1.is_integer() {
                    Self::unify_integers(then, otherwise, "a select")?
                } else if then.1 == otherwise.1 {
                    (then.0, otherwise.0, then.1)
                } else {
                    return Err(internal("a select with branches of different types"));
                };
                if cond_ty != Ty::Bool {
                    return Err(internal("a select with a non-bool condition"));
                }
                if let Some((op, forward)) = minmax_op.filter(|_| narrow_words && ty == Ty::I64) {
                    let (a, b) = if forward {
                        (&then, &otherwise)
                    } else {
                        (&otherwise, &then)
                    };
                    let cond = format!("((int)({a}) {} (int)({b}))", op.symbol());
                    Ok((
                        format!("((long)({cond} ? (int)({then}) : (int)({otherwise})))"),
                        ty,
                    ))
                } else if (recovered_i32 && ty == Ty::I32) || (recovered_wide && ty == Ty::I64) {
                    Ok((format!("select({otherwise}, {then}, {cond})"), ty))
                } else {
                    Ok((format!("({cond} ? {then} : {otherwise})"), ty))
                }
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                let target = Ty::of_scalar(*to)?;
                if matches!(target, Ty::I32 | Ty::U32)
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping)
                    && let Expr::Var(var) = value.as_ref()
                    && self.widened_words.contains(var)
                {
                    return Ok((format!("(({})v{})", target.msl(), var.0), target));
                }
                if matches!(target, Ty::I32 | Ty::U32)
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping)
                    && let Expr::Arith(ArithOp::Shr, input, count) = value.as_ref()
                    && let Some(count) = immediate_count(count)
                    && count < 32
                    && self.is_word_bitwise(input)
                {
                    let input = self.word_bitwise(input)?;
                    return Ok((format!("(({})({input} >> {count}))", target.msl()), target));
                }
                // A 64-bit ring operation followed by a word conversion has
                // the same low bits as the operation in the uint ring.
                if matches!(target, Ty::I32 | Ty::U32)
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping)
                    && let Some(word) = self.reduced_ring_word(value)?
                {
                    return Ok((format!("(({}){word})", target.msl()), target));
                }
                // Reducing a ring shift to a word discards the same high bits
                // whether the reduction happens before or after the shift.
                if matches!(target, Ty::I32 | Ty::U32)
                    && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping)
                    && let Expr::Arith(ArithOp::WrapShl, input, count) = value.as_ref()
                    && let Some(count) = immediate_count(count)
                    && count < 32
                {
                    let input = self.low_shift_word(input)?;
                    return Ok((format!("(({})({input} << {count}))", target.msl()), target));
                }
                let narrow = if matches!(target, Ty::F32)
                    && *policy == StorePolicy::Plain
                    && *rounding == Rounding::NearestEven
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
                let (value, from) = self.expr(value)?;
                let (value, from) = if matches!(from, Ty::I64 | Ty::U64)
                    && let Some(word) = narrow
                {
                    (format!("(({}){value})", word.msl()), word)
                } else {
                    (value, from)
                };
                self.convert_value((value, from), target, *policy, *rounding)
            }
            Expr::Math { func, args } => self.math(*func, args),
            Expr::Load { from, width, .. } => {
                if *width != AccessWidth::W1 {
                    return Err(not_yet("vector loads"));
                }
                let (place, elem) = self.place(from)?;
                if elem == Ty::F16 {
                    // f16 is storage only: a load widens it to float exactly.
                    return Ok((format!("float({place})"), Ty::F32));
                }
                if elem == Ty::Bf16 {
                    // bf16 widens via integer bit shift so subnormals are never flushed.
                    self.helpers.insert(Helper::Bfloat16);
                    return Ok((format!("kir_bf16_to_f32({place})"), Ty::F32));
                }
                Ok((place, elem))
            }
            Expr::Extract { vector, lane } => {
                match vector.as_ref() {
                    Expr::RangeOf(name) => {
                        let msl = self.ranges.get(name).ok_or_else(|| {
                            internal(format!("range `{name}` is not a parameter"))
                        })?;
                        let field = match lane {
                            0 => "x",
                            1 => "y",
                            _ => return Err(internal("a range lane past 1")),
                        };
                        Ok((format!("{msl}.{field}"), Ty::U32))
                    }
                    Expr::SlabOriginOf(buffer) => {
                        let msl = self.slab_origins.get(buffer).ok_or_else(|| {
                            internal(format!("slab origin `{buffer}` is not a parameter"))
                        })?;
                        let field = match lane {
                            0 => "x",
                            1 => "y",
                            _ => return Err(internal("a slab origin lane past 1")),
                        };
                        Ok((format!("{msl}.{field}"), Ty::U64))
                    }
                    Expr::Var(var) => self.wide_lane(*var, *lane),
                    Expr::FieldOf { param, field } => {
                        let (msl, record) = self.records.get(param).ok_or_else(|| {
                            internal(format!("record `{param}` is not a parameter"))
                        })?;
                        let field =
                            record
                                .fields
                                .iter()
                                .find(|f| &f.name == field)
                                .ok_or_else(|| {
                                    internal(format!("record `{param}` has no field `{field}`"))
                                })?;
                        let radix_kir::types::Type::Vector { elem, width } = field.ty else {
                            return Err(internal(
                                "an extract from a record field that is not a vector",
                            ));
                        };
                        if u32::from(*lane) >= width.lanes() {
                            return Err(internal("a vector lane outside its vector"));
                        }
                        let ty = Ty::of_scalar(elem)?.value()?;
                        let offset = field.offset + u32::from(*lane) * elem.size_bytes();
                        Ok((
                            format!(
                                "(*reinterpret_cast<constant {}*>({msl} + {offset}))",
                                ty.msl()
                            ),
                            ty,
                        ))
                    }
                    _ => Err(not_yet("extract (vector values)")),
                }
            }
            Expr::PackedLoad { from, width, align } => self.packed_load(from, *width, *align),
            Expr::IntDot {
                a,
                b,
                acc,
                a_signed,
                b_signed,
            } => self.int_dot((a, b, acc), (*a_signed, *b_signed)),
            Expr::Bitcast { value, to } => {
                let (value, from) = self.expr(value)?;
                match (from, Ty::of_scalar(*to)?) {
                    (Ty::F32, Ty::U32) => Ok((format!("as_type<uint>({value})"), Ty::U32)),
                    (Ty::U32, Ty::F32) => Ok((format!("as_type<float>({value})"), Ty::F32)),
                    _ => Err(not_yet("a bitcast between these types")),
                }
            }
            Expr::FloatFromBits { bits, format } => self.float_from_bits(bits, *format),
            Expr::FloatToBits { value, format } => self.float_to_bits(value, *format),
            Expr::Dot { a, b, width, .. } => self.dot(a, b, *width),
            Expr::MulHi(a, b) => {
                let (a, a_ty) = self.expr(a)?;
                let (b, b_ty) = self.expr(b)?;
                if a_ty != b_ty || !matches!(a_ty, Ty::I64 | Ty::U64) {
                    return Err(not_yet("mul-hi of anything but two i64 or two u64"));
                }
                Ok((format!("mulhi({a}, {b})"), a_ty))
            }
            Expr::Decimal { op, args } => self.decimal(*op, args),
            Expr::Word { op, carrier, a, b } => self.word(*op, *carrier, a, b),
            Expr::Overflows { op, carrier, a, b } => self.overflows(*op, *carrier, a, b),
            Expr::SubgroupBroadcast { value, lane } => {
                let (value, ty) = self.expr(value)?;
                let (lane, lane_ty) = self.expr(lane)?;
                if !ty.is_number() {
                    return Err(not_yet("subgroup broadcast of a non-numeric type"));
                }
                if !lane_ty.is_integer() {
                    return Err(internal("subgroup broadcast with a non-integer lane"));
                }
                Ok((format!("simd_broadcast({value}, ushort({lane}))"), ty))
            }
            Expr::SubgroupShuffle { value, src_lane } => {
                let (value, ty) = self.expr(value)?;
                let (lane, lane_ty) = self.expr(src_lane)?;
                if !ty.is_number() {
                    return Err(not_yet("subgroup shuffle of a non-numeric type"));
                }
                if !lane_ty.is_integer() {
                    return Err(internal("subgroup shuffle with a non-integer lane"));
                }
                Ok((format!("simd_shuffle({value}, ushort({lane}))"), ty))
            }
            Expr::WorkgroupBroadcast { value } => {
                self.line("if (kir_tid.x == 0u && kir_tid.y == 0u && kir_tid.z == 0u) {");
                let (value, ty) = self.expr(value)?;
                let id = self.folds;
                self.folds += 1;
                let cell = format!("kir_wb{id}");
                let c = ty.msl();
                self.kernel_scope
                    .push(format!("threadgroup {c} {cell}[1];"));
                self.line(&format!("{cell}[0] = {value};"));
                self.line("}");
                self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                let out = format!("kir_wb{id}_v");
                self.line(&format!("{c} {out} = {cell}[0];"));
                self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                Ok((out, ty))
            }
            Expr::SubgroupLane => Ok(("kir_sl".to_owned(), Ty::U32)),
            Expr::SubgroupWidth => Ok((format!("{}u", self.simd), Ty::U32)),
            Expr::RangeOf(_) => Err(internal("a range value outside extract")),
            Expr::SlabOriginOf(_) => Err(internal("a slab origin value outside extract")),
            Expr::ThreadId(axis) => Ok((format!("kir_tid.{}", axis_name(*axis)), Ty::U32)),
            Expr::GroupId(axis) => Ok((format!("kir_gid.{}", axis_name(*axis)), Ty::U32)),
            Expr::GroupSize(axis) => Ok((format!("kir_gsz.{}", axis_name(*axis)), Ty::U32)),
            Expr::ExtentOf { buffer, axis } => {
                let read = self.extents.get(&(buffer.clone(), *axis)).ok_or_else(|| {
                    internal(format!("extent {buffer}.{axis} is not a parameter"))
                })?;
                Ok((read.clone(), Ty::U32))
            }
            // A pack is a vector value; the wide store gathers its lanes.
            Expr::Pack { .. } => Err(internal("a pack value outside a wide store")),
        }
    }

    fn word(
        &mut self,
        op: WordOp,
        carrier: ScalarType,
        a: &Expr,
        b: &Expr,
    ) -> Result<Typed, PrintError> {
        let carrier_ty = Ty::of_scalar(carrier)?.value()?;
        let (unsigned_ty, bits) = match carrier_ty {
            Ty::I8 | Ty::U8 => (Ty::U8, 8),
            Ty::I16 | Ty::U16 => (Ty::U16, 16),
            Ty::I32 | Ty::U32 => (Ty::U32, 32),
            Ty::I64 | Ty::U64 => (Ty::U64, 64),
            _ => return Err(internal("a word operation with a non-integer carrier")),
        };
        let (a, a_ty) = self.expr(a)?;
        let (b, b_ty) = self.expr(b)?;
        if a_ty != carrier_ty || b_ty != carrier_ty {
            return Err(internal(
                "a word operation with operands outside its carrier",
            ));
        }
        if op == WordOp::Shl {
            let count = format!("((ulong){b})");
            return Ok((
                format!(
                    "(({})({count} >= {bits}ul ? 0ul : (({}){a} << ({count} & {}ul))))",
                    carrier_ty.msl(),
                    unsigned_ty.msl(),
                    bits - 1
                ),
                carrier_ty,
            ));
        }
        let symbol = match op {
            WordOp::Add => "+",
            WordOp::Sub => "-",
            WordOp::Mul => "*",
            WordOp::Shl => return Err(internal("unreachable word shift")),
        };
        Ok((
            format!(
                "(({})(({}){a} {symbol} ({}){b}))",
                carrier_ty.msl(),
                unsigned_ty.msl(),
                unsigned_ty.msl()
            ),
            carrier_ty,
        ))
    }

    fn overflows(
        &mut self,
        op: WordOp,
        carrier: ScalarType,
        a: &Expr,
        b: &Expr,
    ) -> Result<Typed, PrintError> {
        let carrier_ty = Ty::of_scalar(carrier)?.value()?;
        if !matches!(carrier_ty, Ty::I64 | Ty::U64) {
            return Err(internal("an overflow test outside a 64-bit carrier"));
        }
        let (a, a_ty) = self.expr(a)?;
        let (b, b_ty) = self.expr(b)?;
        if a_ty != carrier_ty || b_ty != carrier_ty {
            return Err(internal(
                "an overflow test with operands outside its carrier",
            ));
        }
        let helper = match op {
            WordOp::Add => "kir_add_overflows",
            WordOp::Sub => "kir_sub_overflows",
            WordOp::Mul => "kir_mul_overflows",
            WordOp::Shl => "kir_shl_overflows",
        };
        self.helpers.insert(Helper::CheckedArithmetic);
        Ok((format!("{helper}({a}, {b})"), Ty::Bool))
    }

    /// Numeric policy and carriers have been made explicit before printing.
    /// Integer arithmetic therefore accepts only operands of one carrier.
    fn arith(&mut self, op: ArithOp, a: Typed, b: Typed) -> Result<Typed, PrintError> {
        if a.1.is_integer() && b.1.is_integer() {
            if matches!(op, ArithOp::Shr | ArithOp::WrapShl) {
                return Self::shift(op, a, b);
            }
            if a.1 != b.1 {
                return Err(internal(format!(
                    "arithmetic between different types {} and {}",
                    a.1.name(),
                    b.1.name(),
                )));
            }
            if let ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul = op {
                return Self::ring(op, a, b);
            }
            let symbol = match op {
                ArithOp::Add => "+",
                ArithOp::Sub => "-",
                ArithOp::Mul => "*",
                ArithOp::BitAnd => "&",
                ArithOp::BitOr => "|",
                ArithOp::BitXor => "^",
                ArithOp::Shl => {
                    return Err(not_yet("an exact left shift (its lost bits need a fault)"));
                }
                op => return Err(not_yet(format!("{} of this type", op.name()))),
            };
            return Ok((format!("({} {symbol} {})", a.0, b.0), a.1));
        }
        let (a, a_ty) = a;
        let (b, b_ty) = b;
        if a_ty != b_ty {
            return Err(internal(format!(
                "arithmetic between different types {} and {}",
                a_ty.name(),
                b_ty.name(),
            )));
        }
        // f32 division follows the tier: an IEEE `/` at the default tier and
        // a `fast::divide` under `relaxed` and `unsafe` (the charter's
        // division bullet).
        if op == ArithOp::Div && a_ty == Ty::F32 && self.tier != KernelTier::Default {
            return Ok((format!("fast::divide({a}, {b})"), a_ty));
        }
        let symbol = match (op, a_ty) {
            (ArithOp::Add, ty) if ty.is_number() => "+",
            (ArithOp::Sub, ty) if ty.is_number() => "-",
            (ArithOp::Mul, ty) if ty.is_number() => "*",
            (ArithOp::Div, Ty::F32) => "/",
            (ArithOp::And, Ty::Bool) => "&&",
            (ArithOp::Or, Ty::Bool) => "||",
            (op, _) => return Err(not_yet(format!("{} of this type", op.name()))),
        };
        Ok((format!("({a} {symbol} {b})"), a_ty))
    }
}
