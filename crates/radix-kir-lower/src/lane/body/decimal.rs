//! `d64` in a lane kernel body.
//!
//! A stored `d64` (a local, a parameter, a tensor cell) is its `i64` mantissa
//! at scale 8 ([`Carrier::D64`]). A `d64` temporary is a wide expression value
//! ([`Carrier::Wide`], KIR `Decimal128`): a 128-bit mantissa at its own scale
//! with a sticky bad flag, the host's exact decimal under a fixed 128-bit
//! carrier (kernels keep the carrier bound). Arithmetic on wide values is
//! exact and never faults; only a store rounds (half-even to scale 8) and
//! range-checks. The kernel tests the bad flag where a wide value lands: at
//! a store, at a comparison and at a conversion to an integer, each as the
//! fatal arithmetic fault. A stored value compared with a stored value is the
//! plain `i64` comparison of the mantissas.

use super::{Body, Carrier, RoundMode, Val, resolve};
use crate::LowerError;
use crate::lane::types::{internal, not_yet};
use radix_kir::build::expr;
use radix_kir::decimal::DecimalRounding;
use radix_kir::ir::{Constant, DecimalOp, StorePolicy};
use radix_kir::{Expr, ScalarType};
use radix_mir::{MirBinOp, MirConstant, MirConversion, MirOperand, MirPlace};
use radix_types::{NumericWidth, Primitive, Type};

/// Whether `operand` is a bare numeric literal MIR leaves unscaled beside a
/// `d64` it is compared with.
pub(super) fn is_numeric_literal(operand: &MirOperand) -> bool {
    matches!(
        operand,
        MirOperand::Constant(
            MirConstant::Int(_)
                | MirConstant::UInt(_)
                | MirConstant::Float(_)
                | MirConstant::Magnus(_)
        )
    )
}

fn wide_op(op: DecimalOp, args: Vec<Expr>) -> Expr {
    expr::decimal(op, args)
}

fn int_literal(value: i64) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value: i128::from(value),
    })
}

impl Body<'_> {
    /// `value` as a wide decimal: a stored value widens, a wide value is
    /// itself.
    #[allow(clippy::wrong_self_convention)]
    pub(super) fn to_wide(&mut self, value: Val) -> Result<Val, LowerError> {
        match value.carrier {
            Carrier::Wide => Ok(value),
            Carrier::D64 => Ok(Val {
                expr: wide_op(DecimalOp::Widen, vec![value.expr]),
                carrier: Carrier::Wide,
            }),
            other => Err(not_yet(format!("a {other:?} operand of d64 arithmetic"))),
        }
    }

    /// The stored form of a decimal: a wide value rounds half-even to scale 8
    /// and leaves the lane through the fatal arithmetic fault when it does
    /// not fit `i64`.
    #[allow(clippy::wrong_self_convention)]
    pub(super) fn to_stored(&mut self, value: Val) -> Result<Val, LowerError> {
        match value.carrier {
            Carrier::D64 => Ok(value),
            Carrier::Wide => {
                let rounded = self.bind(Val {
                    expr: wide_op(DecimalOp::Store, vec![value.expr]),
                    carrier: Carrier::Wide,
                });
                self.fault_if_bad(&rounded);
                Ok(Val {
                    expr: wide_op(DecimalOp::Mantissa(ScalarType::I64), vec![rounded.expr]),
                    carrier: Carrier::D64,
                })
            }
            other => Err(not_yet(format!("a {other:?} stored into a d64"))),
        }
    }

    /// `if value.bad { fault }`.
    fn fault_if_bad(&mut self, value: &Val) {
        self.fault_if(wide_op(DecimalOp::IsBad, vec![value.expr.clone()]));
    }

    pub(super) fn decimal_sqrt(&mut self, value: Val) -> Result<Val, LowerError> {
        let wide = self.to_wide(value)?;
        let wide = self.bind(wide);
        self.fault_if_bad(&wide);
        Ok(Val {
            expr: wide_op(DecimalOp::Sqrt, vec![wide.expr]),
            carrier: Carrier::Wide,
        })
    }

    /// `abs(x)` over a `d64` (stored or wide): widens, checks the sticky bad
    /// flag, and negates when strictly less than zero.
    pub(super) fn decimal_abs(&mut self, value: Val) -> Result<Val, LowerError> {
        let wide = self.to_wide(value)?;
        let wide = self.bind(wide);
        self.fault_if_bad(&wide);
        let zero = self.bind(Val {
            expr: wide_op(DecimalOp::Widen, vec![int_literal(0)]),
            carrier: Carrier::Wide,
        });
        let is_neg = wide_op(
            DecimalOp::Compare(radix_kir::ir::CompareOp::Lt),
            vec![wide.expr.clone(), zero.expr],
        );
        let out = self.fresh();
        self.push(radix_kir::Stmt::Var {
            var: out,
            ty: radix_kir::Type::Decimal128,
        });
        self.push(radix_kir::Stmt::If {
            cond: is_neg,
            then_block: vec![radix_kir::Stmt::Assign {
                var: out,
                value: wide_op(DecimalOp::Neg, vec![wide.expr.clone()]),
            }],
            else_block: vec![radix_kir::Stmt::Assign {
                var: out,
                value: wide.expr,
            }],
        });
        Ok(Val {
            expr: Expr::Var(out),
            carrier: Carrier::Wide,
        })
    }

    /// An arithmetic or comparison operator over two decimals.
    pub(super) fn decimal_binary(
        &mut self,
        op: MirBinOp,
        a: Val,
        b: Val,
    ) -> Result<Val, LowerError> {
        if let Some(compare) = super::compare_op(op) {
            // Two stored values order as their mantissas do.
            if a.carrier == Carrier::D64 && b.carrier == Carrier::D64 {
                return Ok(Val {
                    expr: Expr::compare(compare, a.expr, b.expr),
                    carrier: Carrier::Bool,
                });
            }
            // A comparison reads its operands, so a failure a wide operand
            // carries leaves the lane here.
            let mut wide = Vec::new();
            for operand in [a, b] {
                let carried = operand.carrier == Carrier::Wide;
                let operand = self.to_wide(operand)?;
                let operand = self.bind(operand);
                if carried {
                    self.fault_if_bad(&operand);
                }
                wide.push(operand);
            }
            let (b, a) = (
                wide.pop().expect("two operands"),
                wide.pop().expect("two operands"),
            );
            return Ok(Val {
                expr: wide_op(DecimalOp::Compare(compare), vec![a.expr, b.expr]),
                carrier: Carrier::Bool,
            });
        }
        let decimal = match op {
            MirBinOp::Add => DecimalOp::Add,
            MirBinOp::Sub => DecimalOp::Sub,
            MirBinOp::Mul => DecimalOp::Mul,
            MirBinOp::Div => DecimalOp::Div,
            MirBinOp::Mod => return Err(not_yet("`%` on d64")),
            other => return Err(not_yet(format!("the d64 operation {other:?}"))),
        };
        let (a, b) = (self.to_wide(a)?, self.to_wide(b)?);
        Ok(Val {
            expr: wide_op(decimal, vec![a.expr, b.expr]),
            carrier: Carrier::Wide,
        })
    }

    /// A numeric literal compared with a decimal, which MIR leaves unscaled: the
    /// literal's exact value as a decimal. One whose scale-8 mantissa fits a
    /// stored `d64` is that mantissa; an integer past it is the wide decimal of
    /// the integer (it orders by its size, whatever the stored side holds). A
    /// float is rounded half-even at scale 8, and one that has no `d64` mantissa
    /// is refused by name rather than read as a different number.
    pub(super) fn decimal_literal(&mut self, literal: &MirOperand) -> Result<Val, LowerError> {
        const SCALE: i128 = 100_000_000;
        let stored = |mantissa: i128| {
            i64::try_from(mantissa).ok().map(|mantissa| Val {
                expr: int_literal(mantissa),
                carrier: Carrier::D64,
            })
        };
        let wide_integer = |expr: Expr| Val {
            expr: wide_op(DecimalOp::FromInt, vec![expr]),
            carrier: Carrier::Wide,
        };
        match literal {
            MirOperand::Constant(MirConstant::Int(value)) => Ok(stored(i128::from(*value) * SCALE)
                .unwrap_or_else(|| wide_integer(int_literal(*value)))),
            MirOperand::Constant(MirConstant::UInt(value)) => {
                Ok(stored(i128::from(*value) * SCALE).unwrap_or_else(|| {
                    wide_integer(Expr::Const(Constant::Int {
                        ty: ScalarType::U64,
                        value: i128::from(*value),
                    }))
                }))
            }
            MirOperand::Constant(MirConstant::Float(value)) if value.is_finite() => {
                scaled_float(*value)
                    .and_then(stored)
                    .ok_or_else(|| not_yet("a float literal outside d64 compared with a d64"))
            }
            MirOperand::Constant(MirConstant::Magnus(digits)) => digits
                .parse::<i128>()
                .ok()
                .and_then(|value| value.checked_mul(SCALE))
                .and_then(stored)
                .ok_or_else(|| not_yet("an integer literal past d64 compared with a d64")),
            _ => Err(internal(
                "a literal that is not a number compared with a d64",
            )),
        }
    }

    /// A conversion with a `d64` end: the implicit store into a `d64`,
    /// `integer ↦ d64` and `d64 ↦ integer via <mode>`. `value` is the source
    /// and `target` the carrier of the destination type.
    pub(super) fn decimal_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        value: Val,
        target: Carrier,
    ) -> Result<(), LowerError> {
        if target == Carrier::D64 {
            // The implicit store and `integer ↦ d64` carry no rounding hints and
            // take no inline recovery.
            if conversion.recovery.is_some() || !conversion.params.is_empty() {
                return Err(not_yet("a d64 conversion with a recovery or parameters"));
            }
            let stored = match value.carrier {
                Carrier::D64 | Carrier::Wide => self.to_stored(value)?,
                Carrier::Int | Carrier::UInt => self.decimal_from_integer(value)?,
                _ => return Err(not_yet("a d64 conversion from a non-integer")),
            };
            let stored = self.bind(stored);
            return self.store_place(destination, stored, super::RangeCheck::Required);
        }
        if !value.carrier.is_decimal() {
            return Err(internal("a conversion from a non-d64 to a non-d64"));
        }
        let mode = self.rounding_mode(&conversion.params)?;
        let narrow_i32 = matches!(
            self.types()
                .get(resolve(self.types(), conversion.target_ty)),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
        );
        if narrow_i32 && !matches!(mode, Some(RoundMode::Floor)) {
            return Err(not_yet("a d64 converted to i32 without floor"));
        }
        let to = match self
            .types()
            .get(resolve(self.types(), conversion.target_ty))
        {
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::I32) => {
                ScalarType::I64
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => ScalarType::U64,
            _ => return Err(not_yet("a d64 converted to that integer width")),
        };
        // A decimal rounds half-even into an integer unless the conversion names
        // a rounding, the same default every other target takes.
        let mode = match mode.unwrap_or(RoundMode::HalfEven) {
            RoundMode::Trunc => DecimalRounding::Trunc,
            RoundMode::Floor => DecimalRounding::Floor,
            RoundMode::Ceil => DecimalRounding::Ceil,
            RoundMode::HalfEven => DecimalRounding::HalfEven,
        };
        let (integer, bad) = self.decimal_to_integer(value, mode, to)?;
        let integer = self.bind(integer);
        let bad = self.bind(bad);
        let bad = if narrow_i32 {
            expr::or(
                bad.expr,
                expr::or(
                    expr::lt(
                        integer.expr.clone(),
                        expr::lit_int(ScalarType::I64, i128::from(i32::MIN)),
                    ),
                    expr::gt(
                        integer.expr.clone(),
                        expr::lit_int(ScalarType::I64, i128::from(i32::MAX)),
                    ),
                ),
            )
        } else {
            bad.expr
        };
        let result = match conversion.recovery.as_ref() {
            // A value that does not fit takes the recovery value.
            Some(recovery) => {
                let fallback = self.operand(recovery, Some(target))?;
                let fallback = self.coerce_with(fallback, target, StorePolicy::Plain)?;
                Val {
                    expr: expr::select(bad, fallback, integer.expr),
                    carrier: target,
                }
            }
            None => {
                self.fault_if(bad);
                integer
            }
        };
        let result = self.bind(result);
        self.store_place(destination, result, super::RangeCheck::Required)
    }

    /// Negation of a decimal.
    pub(super) fn decimal_negate(&mut self, value: Val) -> Result<Val, LowerError> {
        let value = self.to_wide(value)?;
        Ok(Val {
            expr: wide_op(DecimalOp::Neg, vec![value.expr]),
            carrier: Carrier::Wide,
        })
    }

    /// `integer ↦ d64`: the integer at scale 8, stored (rounded, range-checked).
    pub(super) fn decimal_from_integer(&mut self, value: Val) -> Result<Val, LowerError> {
        let wide = Val {
            expr: wide_op(DecimalOp::FromInt, vec![value.expr]),
            carrier: Carrier::Wide,
        };
        self.to_stored(wide)
    }

    /// `d64 ↦ i64` or `u64` by `mode`: `None` for an integer width the lowering
    /// does not take. The result is the integer and, with it, the flag that is
    /// set when the decimal does not fit.
    pub(super) fn decimal_to_integer(
        &mut self,
        value: Val,
        mode: DecimalRounding,
        to: ScalarType,
    ) -> Result<(Val, Val), LowerError> {
        let wide = self.to_wide(value)?;
        let rounded = self.bind(Val {
            expr: wide_op(DecimalOp::ToInt { mode, to }, vec![wide.expr]),
            carrier: Carrier::Wide,
        });
        let carrier = if to == ScalarType::U64 {
            Carrier::UInt
        } else {
            Carrier::Int
        };
        let integer = Val {
            expr: wide_op(DecimalOp::Mantissa(to), vec![rounded.expr.clone()]),
            carrier,
        };
        let bad = Val {
            expr: wide_op(DecimalOp::IsBad, vec![rounded.expr]),
            carrier: Carrier::Bool,
        };
        Ok((integer, bad))
    }
}

/// A finite float's exact value at scale 8, rounded half-even, or `None` when
/// the scaled value does not fit an `i64` mantissa. The binary value is read
/// as it is: scaling it in floating point would round twice.
fn scaled_float(value: f64) -> Option<i128> {
    const SCALE: i128 = 100_000_000;
    let bits = value.to_bits();
    let negative = bits >> 63 == 1;
    let exponent = i32::try_from((bits >> 52) & 0x7ff).expect("eleven bits");
    let fraction = i128::from(bits & ((1 << 52) - 1));
    // value = mantissa * 2^power.
    let (mantissa, power) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent - 1075)
    };
    let numerator = mantissa * SCALE;
    let magnitude = if power >= 0 {
        // Past 2^63 the stored mantissa cannot hold it.
        numerator.checked_mul(1_i128.checked_shl(u32::try_from(power).ok()?)?)?
    } else {
        let shift = u32::try_from(-power).ok()?;
        if shift >= 127 {
            // Below one part in 2^126 of a unit: under half, so it rounds to zero.
            0
        } else {
            let (whole, rest) = (numerator >> shift, numerator & ((1_i128 << shift) - 1));
            let half = 1_i128 << (shift - 1);
            match rest.cmp(&half) {
                std::cmp::Ordering::Greater => whole + 1,
                std::cmp::Ordering::Equal => whole + (whole & 1),
                std::cmp::Ordering::Less => whole,
            }
        }
    };
    Some(if negative { -magnitude } else { magnitude })
}
