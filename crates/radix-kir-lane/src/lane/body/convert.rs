//! Explicit conversions, witness ranged-int policies, and float-to-int rounding.

use super::ops::{convert_with, int_const, uint_const};
use super::store::{out_of_range, policy_of};
use super::{Body, RangeCheck, Val};
use crate::LowerError;
use crate::lane::types::{
    Carrier, bits_width, carrier, half_float_format, internal, modular_width, narrow_policy_scalar,
    not_yet, param_float_format, plain_int_range, plain_int_width, ranged_int_spec, resolve,
    witness_ranged_int_policy,
};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, Constant, MathFn, Rounding, StorePolicy, UnaryOp};
use radix_kir::{Expr, FAULT_FATAL_ARITHMETIC, ScalarType, Stmt};
use radix_lexer::Symbol;
use radix_mir::{MirConstant, MirConversion, MirConversionFlavor, MirOperand, MirPlace, MirType};
use radix_types::{IntPolicy, NumericWidth, Primitive, Type};

#[derive(Clone, Copy)]
pub(super) enum RoundMode {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

/// The exact power-of-two compare limits of an integer width: a rounded value
/// converts when `low <= value < high`.
pub(super) fn int_bounds(width: NumericWidth) -> Result<(f64, f64), LowerError> {
    Ok(match width {
        NumericWidth::I8 => (-128.0, 128.0),
        NumericWidth::U8 => (0.0, 256.0),
        NumericWidth::I16 => (-32_768.0, 32_768.0),
        NumericWidth::U16 => (0.0, 65_536.0),
        NumericWidth::I32 => (-2_147_483_648.0, 2_147_483_648.0),
        NumericWidth::U32 => (0.0, 4_294_967_296.0),
        NumericWidth::I64 => (-9_223_372_036_854_775_808.0, 9_223_372_036_854_775_808.0),
        NumericWidth::U64 => (0.0, 18_446_744_073_709_551_616.0),
        other => return Err(not_yet(format!("a float converted to width {other:?}"))),
    })
}

fn one_of(carrier: Carrier) -> Expr {
    match carrier {
        Carrier::UInt => uint_const(1),
        _ => int_const(1),
    }
}

// These shifts cannot discard a set bit: the constructed patterns fit in u32.
fn shift(value: Expr, count: Expr) -> Expr {
    Expr::arith(ArithOp::WrapShl, value, count)
}

/// Decode supported parameterized floats while retaining their raw encoding in the source slot.
fn decode_param_float(word: Expr, format: radix_types::FloatFormat) -> Expr {
    let (e, m) = (format.exp_bits(), format.mant_bits());
    let pattern = if m == 0 {
        // UE8M0 exponent zero is 2^-127, the one binary32 subnormal.
        expr::select(
            expr::eq(word.clone(), uint_const(0)),
            uint_const(0x0040_0000),
            expr::select(
                expr::eq(word.clone(), uint_const(255)),
                uint_const(0x7fc0_0000),
                shift(word, uint_const(23)),
            ),
        )
    } else {
        let sign = shift(
            expr::bit_and(word.clone(), uint_const(1 << (e + m))),
            uint_const(u64::from(31 - e - m)),
        );
        let exponent = expr::bit_and(
            expr::shr(word.clone(), uint_const(m.into())),
            uint_const((1 << e) - 1),
        );
        let mantissa = expr::bit_and(word.clone(), uint_const((1 << m) - 1));
        let bias = (1u64 << (e - 1)) - 1;
        let normal = expr::bit_or(
            shift(
                expr::add(exponent.clone(), uint_const(127 - bias)),
                uint_const(23),
            ),
            shift(mantissa.clone(), uint_const(23 - u64::from(m))),
        );
        // The few subnormal encodings are exactly representable in binary32.
        let mut subnormal = uint_const(0);
        for i in 1..(1u64 << m) {
            let value = (i as f32) * 2f32.powi(1 - bias as i32 - i32::from(m));
            subnormal = expr::select(
                expr::eq(mantissa.clone(), uint_const(i)),
                uint_const(u64::from(value.to_bits())),
                subnormal,
            );
        }
        let special = expr::bit_or(
            uint_const(0x7f80_0000),
            shift(mantissa, uint_const(23 - u64::from(m))),
        );
        let magnitude = expr::select(
            expr::eq(exponent.clone(), uint_const((1 << e) - 1)),
            special,
            expr::select(expr::eq(exponent, uint_const(0)), subnormal, normal),
        );
        expr::bit_or(sign, magnitude)
    };
    expr::bitcast(super::convert(pattern, ScalarType::U32), ScalarType::F32)
}

/// Round an f32 to a signed small IEEE format, retaining its raw bits.
/// The decision boundaries are exact binary32 values, including the midpoint
/// between the largest finite number and infinity. Ties use the format oracle.
fn encode_small_f32(bits: Expr, format: radix_types::FloatFormat) -> Expr {
    let mantissa_bits = format.mant_bits();
    let inf = ((1u64 << format.exp_bits()) - 1) << mantissa_bits;
    let magnitude = expr::bit_and(bits.clone(), uint_const(0x7fff_ffff));
    let finite = choose_small_f32(&magnitude, format, 0, inf, true);
    let payload = expr::bit_and(
        expr::shr(magnitude.clone(), uint_const(u64::from(23 - mantissa_bits))),
        uint_const((1 << mantissa_bits) - 1),
    );
    let payload = expr::select(
        expr::eq(payload.clone(), uint_const(0)),
        uint_const(1 << (mantissa_bits - 1)),
        payload,
    );
    let nan = expr::bit_or(uint_const(inf), payload);
    let encoded = expr::select(expr::gt(magnitude, uint_const(0x7f80_0000)), nan, finite);
    let sign = expr::shr(
        expr::bit_and(bits, uint_const(0x8000_0000)),
        uint_const(u64::from(31 - format.exp_bits() - mantissa_bits)),
    );
    expr::bit_or(sign, encoded)
}

/// Binary search over monotonically ordered positive encodings.
fn choose_small_f32(
    bits: &Expr,
    format: radix_types::FloatFormat,
    lo: u64,
    hi: u64,
    has_inf: bool,
) -> Expr {
    if lo == hi {
        return uint_const(lo);
    }
    let upper = (lo + hi + 1) / 2;
    let lower_value = format.decode_to_f64(upper - 1);
    let inf = ((1u64 << format.exp_bits()) - 1) << format.mant_bits();
    let upper_value = if has_inf && upper == inf {
        lower_value + (lower_value - format.decode_to_f64(upper - 2))
    } else {
        format.decode_to_f64(upper)
    };
    let midpoint = (lower_value + upper_value) * 0.5;
    let boundary = uint_const(u64::from((midpoint as f32).to_bits()));
    let test = if format.encode_f64(midpoint) == upper {
        expr::ge(bits.clone(), boundary)
    } else {
        expr::gt(bits.clone(), boundary)
    };
    expr::select(
        test,
        choose_small_f32(bits, format, upper, hi, has_inf),
        choose_small_f32(bits, format, lo, upper - 1, has_inf),
    )
}

/// UE8M0 reserves 255 for NaN and has a finite, nonzero domain.
fn encode_ue8m0_f32(bits: Expr, format: radix_types::FloatFormat) -> Expr {
    let valid = expr::and(
        expr::ge(bits.clone(), uint_const(0x0020_0000)),
        expr::le(bits.clone(), uint_const(0x7f00_0000)),
    );
    expr::select(
        valid,
        choose_small_f32(&bits, format, 0, 254, false),
        uint_const(255),
    )
}

/// Round a positive integer directly to UE8M0. Converting through f32 can
/// double-round integers adjacent to a power-of-two midpoint.
fn encode_ue8m0_integer(value: Expr, signed: bool, format: radix_types::FloatFormat) -> Expr {
    fn choose(value: &Expr, format: radix_types::FloatFormat, lo: u64, hi: u64) -> Expr {
        if lo == hi {
            return uint_const(lo);
        }
        let upper = (lo + hi + 1) / 2;
        // Between 1 and 2 the midpoint is 1.5. Every later midpoint is
        // an integer, including the 2^63..2^64 interval.
        let threshold = if upper == 128 {
            2
        } else {
            3u64 << (upper - 129)
        };
        let tie_up = upper == 128 || format.encode_f64(threshold as f64) == upper;
        let test = if tie_up {
            expr::ge(value.clone(), uint_const(threshold))
        } else {
            expr::gt(value.clone(), uint_const(threshold))
        };
        expr::select(
            test,
            choose(value, format, upper, hi),
            choose(value, format, lo, upper - 1),
        )
    }
    let positive = if signed {
        expr::gt(value.clone(), int_const(0))
    } else {
        expr::gt(value.clone(), uint_const(0))
    };
    let unsigned = if signed {
        super::convert(value, ScalarType::U64)
    } else {
        value
    };
    expr::select(
        positive,
        choose(&unsigned, format, 127, 191),
        uint_const(255),
    )
}

impl Body<'_> {
    pub(super) fn convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        if !matches!(
            conversion.flavor,
            MirConversionFlavor::Cast | MirConversionFlavor::Runtime
        ) {
            return Err(not_yet("a conversion of a proven narrowing"));
        }
        let witness_policy =
            witness_ranged_int_policy(self.types(), conversion.target_ty).map(|(policy, _)| policy);
        let (operand, witness_bounds) = match args {
            [operand] => (operand, None),
            [operand, lo, hi] if witness_policy.is_some() => (operand, Some((lo, hi))),
            _ => return Err(internal("a conversion with other than one argument")),
        };
        let value = self.operand(operand, carrier(self.types(), conversion.source_ty).ok())?;
        let value = self.bind(value);
        if bits_width(self.types(), conversion.source_ty).is_some()
            || bits_width(self.types(), conversion.target_ty).is_some()
        {
            return self.bits_convert(destination, conversion, value);
        }
        let target = carrier(self.types(), conversion.target_ty)?;
        let source_format = param_float_format(self.types(), conversion.source_ty);
        let target_format = param_float_format(self.types(), conversion.target_ty);
        let value = if let Some(format) = source_format {
            if target_format == Some(format) {
                return self.store_place(destination, value, RangeCheck::Required);
            }
            let decoded = Val {
                expr: decode_param_float(value.expr, format),
                carrier: Carrier::F32,
            };
            if target_format.is_none() {
                if target.is_int() {
                    let decoded = self.bind(decoded);
                    return self.float_to_int(destination, conversion, decoded, operand);
                }
                if !matches!(target, Carrier::F32 | Carrier::F64) {
                    return Err(not_yet("parameterized float conversion to this type"));
                }
                let (result, range_check) = self.convert_to_float(conversion, decoded, target)?;
                let result = self.bind(result);
                return self.store_place(destination, result, range_check);
            }
            self.bind(decoded)
        } else {
            value
        };
        if let Some(format) = target_format {
            if !format.is_signed()
                && matches!(
                    plain_int_width(self.types(), conversion.source_ty),
                    Some(NumericWidth::I32 | NumericWidth::U32)
                )
            {
                let encoded = Val {
                    expr: encode_ue8m0_integer(value.expr, value.carrier == Carrier::Int, format),
                    carrier: Carrier::UInt,
                };
                return self.store_place(destination, encoded, RangeCheck::Required);
            }
        }
        let value = if target_format.is_some()
            && (matches!(
                plain_int_width(self.types(), conversion.source_ty),
                Some(NumericWidth::I8 | NumericWidth::U8 | NumericWidth::I16 | NumericWidth::U16)
            ) || (target_format.is_some_and(|format| format.is_signed())
                && matches!(
                    plain_int_width(self.types(), conversion.source_ty),
                    Some(NumericWidth::I32 | NumericWidth::U32)
                ))) {
            // Every 16-bit integer is exact in binary32. For the admitted signed
            // small formats, all rounding boundaries are also exact integers
            // below 2^24; larger magnitudes already overflow the format.
            let expr = self.coerce(value, Carrier::F32)?;
            self.bind(Val {
                expr,
                carrier: Carrier::F32,
            })
        } else {
            value
        };
        if let Some(format) = target_format {
            if value.carrier != Carrier::F32 {
                return Err(not_yet("numeric conversion to a parameterized float"));
            }
            let bits = super::convert(expr::bitcast(value.expr, ScalarType::U32), ScalarType::U64);
            let bits = self.bind(Val {
                expr: bits,
                carrier: Carrier::UInt,
            });
            let encoded = Val {
                expr: if format.is_signed() {
                    encode_small_f32(bits.expr, format)
                } else {
                    encode_ue8m0_f32(bits.expr, format)
                },
                carrier: Carrier::UInt,
            };
            return self.store_place(destination, encoded, RangeCheck::Required);
        }
        if value.carrier.is_decimal() || target.is_decimal() {
            return self.decimal_convert(destination, conversion, value, target);
        }
        let (result, range_check) = match (value.carrier, target) {
            (
                Carrier::Int | Carrier::UInt | Carrier::F32 | Carrier::F64,
                Carrier::F32 | Carrier::F64,
            ) => self.convert_to_float(conversion, value, target)?,
            // Integers keep their exact value; the width applies at the store,
            // and a plain target the value may not fit is checked here.
            (from, to) if from.is_int() && to.is_int() => {
                self.convert_int_to_int(conversion, value, to, witness_policy, witness_bounds)?
            }
            (Carrier::F32 | Carrier::F64, to) if to.is_int() => {
                return self.float_to_int(destination, conversion, value, operand);
            }
            (from, to) => {
                return Err(not_yet(format!("a conversion from {from:?} to {to:?}")));
            }
        };
        let result = self.bind(result);
        // A conversion that checked its value has nothing left to check.
        self.store_place(destination, result, range_check)?;
        self.record_const_convert(destination, conversion, operand);
        Ok(())
    }

    fn convert_to_float(
        &mut self,
        conversion: &MirConversion,
        value: Val,
        target: Carrier,
    ) -> Result<(Val, RangeCheck), LowerError> {
        let expr = self.coerce(value, target)?;
        let expr = match half_float_format(self.types(), conversion.target_ty) {
            Some(format)
                if half_float_format(self.types(), conversion.source_ty) != Some(format) =>
            {
                expr::float_from_bits(expr::float_to_bits(expr, format), format)
            }
            _ => expr,
        };
        Ok((
            Val {
                expr,
                carrier: target,
            },
            RangeCheck::Required,
        ))
    }

    fn convert_int_to_int(
        &mut self,
        conversion: &MirConversion,
        value: Val,
        to: Carrier,
        witness_policy: Option<IntPolicy>,
        witness_bounds: Option<(&MirOperand, &MirOperand)>,
    ) -> Result<(Val, RangeCheck), LowerError> {
        if let (Some((lo_op, hi_op)), Some(policy)) = (witness_bounds, witness_policy) {
            let result = self.apply_witness_ranged_int(
                value,
                to,
                policy,
                lo_op,
                hi_op,
                conversion.recovery.as_ref(),
            )?;
            return Ok((result, RangeCheck::AlreadyInRange));
        }
        if let Some((policy, _, lo, hi)) = ranged_int_spec(self.types(), conversion.target_ty)
            && matches!(policy, IntPolicy::Saturating | IntPolicy::Wrapping)
        {
            let result = self.apply_ranged_int(value, to, policy, lo, hi)?;
            return Ok((result, RangeCheck::AlreadyInRange));
        }
        if let Some(width) = modular_width(self.types(), conversion.target_ty) {
            let coerced = self.coerce_with(value, to, StorePolicy::Wrapping)?;
            let reduced = self.reduce_modular(coerced, width)?;
            let expr = if matches!(width, NumericWidth::I64 | NumericWidth::U64) {
                reduced
            } else {
                super::convert(reduced, to.scalar())
            };
            return Ok((Val { expr, carrier: to }, RangeCheck::AlreadyInRange));
        }
        if let Some(narrow) = narrow_policy_scalar(self.types(), conversion.target_ty) {
            let coerced = self.coerce_with(value, to, StorePolicy::Saturating)?;
            let expr = super::convert(
                convert_with(coerced, narrow, StorePolicy::Saturating),
                to.scalar(),
            );
            return Ok((Val { expr, carrier: to }, RangeCheck::AlreadyInRange));
        }
        let (value, range_check) = self.checked_integer(conversion, value, to)?;
        let policy = policy_of(self.types(), conversion.target_ty);
        Ok((
            Val {
                expr: self.coerce_with(value, to, policy)?,
                carrier: to,
            },
            range_check,
        ))
    }

    /// Enforce a `WitnessRangedInt` store policy against runtime bounds `(lo, hi)`.
    fn apply_witness_ranged_int(
        &mut self,
        value: Val,
        to: Carrier,
        policy: IntPolicy,
        lo_op: &MirOperand,
        hi_op: &MirOperand,
        recovery: Option<&MirOperand>,
    ) -> Result<Val, LowerError> {
        let lo_val = self.operand(lo_op, Some(value.carrier))?;
        let hi_val = self.operand(hi_op, Some(value.carrier))?;
        let lo_expr = self.coerce_with(lo_val, value.carrier, StorePolicy::Plain)?;
        let hi_expr = self.coerce_with(hi_val, value.carrier, StorePolicy::Plain)?;
        let lo = self.bind(Val {
            expr: lo_expr,
            carrier: value.carrier,
        });
        let hi = self.bind(Val {
            expr: hi_expr,
            carrier: value.carrier,
        });
        match policy {
            IntPolicy::Trapping => self.witness_trapping(value, to, lo, hi, recovery),
            IntPolicy::Saturating => self.witness_saturating(value, to, lo, hi),
            IntPolicy::Wrapping => self.witness_wrapping(value, to, lo, hi),
        }
    }

    fn witness_trapping(
        &mut self,
        value: Val,
        to: Carrier,
        lo: Val,
        hi: Val,
        recovery: Option<&MirOperand>,
    ) -> Result<Val, LowerError> {
        let outside = expr::or(
            expr::lt(value.expr.clone(), lo.expr),
            expr::gt(value.expr.clone(), hi.expr),
        );
        let Some(recovery) = recovery else {
            let code = self.checked_code_or_arithmetic();
            self.fault_with(outside, code, None);
            return Ok(Val {
                expr: self.coerce_with(value, to, StorePolicy::Plain)?,
                carrier: to,
            });
        };
        let fallback = self.operand(recovery, Some(to))?;
        if !fallback.carrier.is_int() {
            return Err(internal("a recovery value that is not an integer"));
        }
        let fallback_expr = self.coerce_with(fallback, to, StorePolicy::Plain)?;
        let fallback = self.bind(Val {
            expr: fallback_expr,
            carrier: to,
        });
        let kept = self.coerce_with(value, to, StorePolicy::Plain)?;
        Ok(Val {
            expr: expr::select(outside, fallback.expr, kept),
            carrier: to,
        })
    }

    fn witness_saturating(
        &mut self,
        value: Val,
        to: Carrier,
        lo: Val,
        hi: Val,
    ) -> Result<Val, LowerError> {
        let clamped = expr::select(
            expr::lt(value.expr.clone(), lo.expr.clone()),
            lo.expr,
            expr::select(
                expr::gt(value.expr.clone(), hi.expr.clone()),
                hi.expr,
                value.expr,
            ),
        );
        Ok(Val {
            expr: self.coerce_with(
                Val {
                    expr: clamped,
                    carrier: value.carrier,
                },
                to,
                StorePolicy::Plain,
            )?,
            carrier: to,
        })
    }

    fn witness_wrapping(
        &mut self,
        value: Val,
        to: Carrier,
        lo: Val,
        hi: Val,
    ) -> Result<Val, LowerError> {
        let span = self.bind(Val {
            expr: Expr::arith(
                ArithOp::WrapAdd,
                Expr::arith(ArithOp::WrapSub, hi.expr, lo.expr.clone()),
                one_of(value.carrier),
            ),
            carrier: value.carrier,
        });
        let span_u = self.bind(Val {
            expr: convert_with(span.expr, ScalarType::U64, StorePolicy::Wrapping),
            carrier: Carrier::UInt,
        });
        let pos_dist = convert_with(
            Expr::arith(ArithOp::WrapSub, value.expr.clone(), lo.expr.clone()),
            ScalarType::U64,
            StorePolicy::Wrapping,
        );
        let neg_dist = convert_with(
            Expr::arith(
                ArithOp::WrapSub,
                Expr::arith(ArithOp::WrapSub, lo.expr.clone(), one_of(value.carrier)),
                value.expr.clone(),
            ),
            ScalarType::U64,
            StorePolicy::Wrapping,
        );
        let rem_pos = expr::rem(pos_dist, span_u.expr.clone());
        let rem_neg = expr::rem(neg_dist, span_u.expr.clone());
        let span_m1 = Expr::arith(ArithOp::WrapSub, span_u.expr, uint_const(1));
        let offset_u64 = expr::select(
            expr::ge(value.expr, lo.expr.clone()),
            rem_pos,
            Expr::arith(ArithOp::WrapSub, span_m1, rem_neg),
        );
        let landed = match to {
            Carrier::UInt => Expr::arith(
                ArithOp::WrapAdd,
                convert_with(lo.expr, ScalarType::U64, StorePolicy::Wrapping),
                offset_u64,
            ),
            Carrier::Int => Expr::arith(
                ArithOp::WrapAdd,
                convert_with(lo.expr, ScalarType::I64, StorePolicy::Wrapping),
                convert_with(offset_u64, ScalarType::I64, StorePolicy::Wrapping),
            ),
            _ => return Err(not_yet("a non-integer target carrier for witness wrapping")),
        };
        Ok(Val {
            expr: landed,
            carrier: to,
        })
    }

    /// The value of an integer conversion into a plain integer type, once it
    /// is known to fit: a value outside the target's range takes the
    /// conversion's recovery value, or leaves the lane through the conversion's
    /// own fault site (the generic arithmetic fault when it has none). A
    /// policy word, a proven narrowing and a widening need no check; the
    /// store applies the policy.
    fn checked_integer(
        &mut self,
        conversion: &MirConversion,
        value: Val,
        to: Carrier,
    ) -> Result<(Val, RangeCheck), LowerError> {
        let target = conversion.target_ty;
        let widening = match (
            plain_int_width(self.types(), conversion.source_ty),
            plain_int_width(self.types(), target),
        ) {
            (Some(from), Some(into)) => NumericWidth::is_widening_assignable(from, into),
            _ => false,
        };
        let range = plain_int_range(self.types(), target);
        let (Some((low, high)), false) = (range, widening) else {
            return Ok((value, RangeCheck::Required));
        };
        // Only a runtime conversion or an implicit store can fail; a static
        // cast and a proven narrowing cannot.
        if conversion.flavor != MirConversionFlavor::Runtime && conversion.store.is_none() {
            return Ok((value, RangeCheck::Required));
        }
        if conversion.flavor == MirConversionFlavor::Proven {
            return Ok((value, RangeCheck::Required));
        }
        let value = self.bind(value);
        let Some(outside) = out_of_range(&value, low, high) else {
            return Ok((value, RangeCheck::Required));
        };
        match conversion.recovery.as_ref() {
            Some(recovery) => {
                let fallback = self.operand(recovery, Some(to))?;
                if !fallback.carrier.is_int() {
                    return Err(internal("a recovery value that is not an integer"));
                }
                let fallback_expr = self.coerce_with(fallback, to, StorePolicy::Plain)?;
                let fallback = self.bind(Val {
                    expr: fallback_expr,
                    carrier: to,
                });
                // Both arms are in `to`'s carrier; the value is brought over
                // only on the arm that keeps it.
                let kept = self.coerce_with(value, to, StorePolicy::Plain)?;
                Ok((
                    Val {
                        expr: expr::select(outside, fallback.expr, kept),
                        carrier: to,
                    },
                    RangeCheck::AlreadyInRange,
                ))
            }
            None => {
                let code = self.checked_code_or_arithmetic();
                self.fault_with(outside, code, None);
                Ok((value, RangeCheck::AlreadyInRange))
            }
        }
    }

    // Intra-block, backwards proof only. Each dependency is read at the point
    // of its defining statement, so later writes cannot invalidate its value.
    // Unknown calls and projections stop the proof; no CFG or loop facts are assumed.
    fn f32_interval(
        &self,
        operand: &MirOperand,
        before: usize,
        budget: &mut usize,
    ) -> Option<(f64, f64)> {
        use radix_mir::{
            MirCollectionOp, MirIntrinsic, MirPlaceBase, MirStatementKind, MirValueKind,
        };
        *budget = budget.checked_sub(1)?;
        let place = match operand {
            MirOperand::Constant(MirConstant::Float(v)) => {
                let v = *v as f32;
                return v.is_finite().then_some((f64::from(v), f64::from(v)));
            }
            MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
            MirOperand::Temp(id) => MirPlace::temp(*id),
            _ => return None,
        };
        let block = self.function().blocks.get(self.at.0)?;
        for (index, statement) in block.statements[..before].iter().enumerate().rev() {
            let destination = match &statement.kind {
                MirStatementKind::Assign { place, .. } => Some(place),
                MirStatementKind::RuntimeCall { destination, call } => {
                    if !matches!(
                        &call.intrinsic,
                        MirIntrinsic::Convert(c) if c.recovery_block.is_none()
                    ) && !matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(
                            MirCollectionOp::Minimum | MirCollectionOp::Maximum
                        )
                    ) {
                        return None;
                    }
                    destination.as_ref()
                }
                // Calls may mutate an aliased slot.
                MirStatementKind::Call { .. } => return None,
                MirStatementKind::Construct { destination, .. } => Some(destination),
            };
            let Some(destination) = destination else {
                continue;
            };
            if !destination.projections.is_empty() {
                return None;
            }
            if destination.base != place.base {
                continue;
            }
            return match &statement.kind {
                MirStatementKind::Assign { value, .. }
                    if matches!(
                        self.types().get(resolve(self.types(), value.ty)),
                        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                    ) =>
                {
                    match &value.kind {
                        MirValueKind::Operand(value) => self.f32_interval(value, index, budget),
                        _ => None,
                    }
                }
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::Convert(c)
                        if matches!(
                            self.types().get(resolve(self.types(), c.target_ty)),
                            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                        ) && carrier(self.types(), c.source_ty)
                            .ok()
                            .is_some_and(|c| c.is_int()) =>
                    {
                        // Every integer carrier, including u64, converts to finite f32.
                        Some((-18446744073709551616.0, 18446744073709551616.0))
                    }
                    MirIntrinsic::Collection(
                        op @ (MirCollectionOp::Minimum | MirCollectionOp::Maximum),
                    ) if matches!(
                        self.types().get(resolve(self.types(), call.return_ty)),
                        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                    ) =>
                    {
                        let [a, b] = call.args.as_slice() else {
                            return None;
                        };
                        let (al, ah) = self.f32_interval(a, index, budget)?;
                        let (bl, bh) = self.f32_interval(b, index, budget)?;
                        if *op == MirCollectionOp::Minimum {
                            Some((al.min(bl), ah.min(bh)))
                        } else {
                            Some((al.max(bl), ah.max(bh)))
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
        }
        // Only a non-parameter trapping local is guaranteed finite at every read.
        if let MirPlaceBase::Local(id) = place.base
            && !self.function().params.iter().any(|p| p.local == id)
            && let Ok(ty) = self.place_type(&place)
            && matches!(
                crate::lane::types::policy_float(self.types(), ty),
                Some((radix_types::FloatPolicy::Trapping, NumericWidth::F32))
            )
        {
            return Some((-(f32::MAX as f64), f32::MAX as f64));
        }
        None
    }

    /// Float to integer, rounded by the named mode, taking the recovery value
    /// when the rounded value is outside the target's range (NaN included).
    fn float_to_int(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        value: Val,
        operand: &MirOperand,
    ) -> Result<(), LowerError> {
        let mode = self
            .rounding_mode(&conversion.params)?
            .unwrap_or(RoundMode::Trunc);
        let proven = param_float_format(self.types(), conversion.source_ty).is_none()
            && value.carrier == Carrier::F32
            && matches!(mode, RoundMode::Floor)
            // Do not elide an eager fallback read that can emit a bounds fault.
            && conversion.recovery.as_ref().is_some_and(|fallback| match fallback {
                MirOperand::Place(place) => place.projections.is_empty(),
                MirOperand::Constant(_) | MirOperand::Temp(_) | MirOperand::Value(_) => true,
            })
            && matches!(
                self.types()
                    .get(resolve(self.types(), conversion.target_ty)),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
            )
            && self.call_stack.len() == 1
            && self
                .f32_interval(operand, self.at.1, &mut 128)
                .is_some_and(|(lo, hi)| lo >= -2147483648.0 && hi < 2147483648.0);
        if value.carrier == Carrier::F32
            && matches!(
                self.types()
                    .get(resolve(self.types(), conversion.target_ty)),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
            )
            && !conversion.params.is_empty()
            && !matches!(mode, RoundMode::Floor)
        {
            return Err(not_yet(
                "an f32 converted to i64 with a hint other than floor",
            ));
        }
        let fault_code = if conversion.recovery.is_none() {
            self.checked_slot("a float to integer conversion")?
        } else {
            FAULT_FATAL_ARITHMETIC
        };
        self.rounded_float_to_int(
            destination,
            conversion.target_ty,
            conversion.recovery.as_ref(),
            mode,
            value,
            fault_code,
            proven,
        )
    }

    /// Round a floating receiver in its float carrier, guard the signed
    /// integer range, then store the integer result. Intrinsic rounding and
    /// explicit float-to-integer conversions share this fault-preserving core.
    pub(super) fn rounded_float_to_int(
        &mut self,
        destination: &MirPlace,
        target_ty: MirType,
        recovery: Option<&MirOperand>,
        mode: RoundMode,
        value: Val,
        fault_code: u32,
        proven: bool,
    ) -> Result<(), LowerError> {
        // An `f32` source is rounded and compared as binary32 even on a target
        // that supports binary64: the rounded value and every integer bound are
        // exactly representable in binary32 (see `int_bounds`).
        let in_f32 = value.carrier == Carrier::F32;
        let wide = if in_f32 {
            value
        } else {
            Val {
                expr: self.coerce(value, Carrier::F64)?,
                carrier: Carrier::F64,
            }
        };
        let float_ty = if in_f32 {
            ScalarType::F32
        } else {
            ScalarType::F64
        };
        let width = match self.types().get(resolve(self.types(), target_ty)) {
            Type::SizedNumeric(Primitive::Int, width) => *width,
            Type::Primitive(Primitive::Int | Primitive::Signed) => NumericWidth::I64,
            other => return Err(not_yet(format!("a float converted to {other:?}"))),
        };
        let target = carrier(self.types(), target_ty)?;
        let (low, high) = int_bounds(width)?;
        let flit = |v: f64| {
            Expr::Const(Constant::Float {
                ty: float_ty,
                value: v,
            })
        };
        // The bounds are integral, so floor(x) fits exactly when x does (NaN
        // fails both ordered comparisons). A fitting literal fallback can be
        // selected in i32; otherwise preserve the fallback's full carrier.
        if in_f32
            && width == NumericWidth::I32
            && matches!(mode, RoundMode::Floor)
            && let Some(recovery) = recovery
        {
            // A literal is a complete value proof, including finiteness after
            // rounding the source to binary32. Do not infer this from clamp
            // bounds alone: a NaN can pass through a floating extremum.
            if matches!(recovery, MirOperand::Constant(MirConstant::Int(_)))
                && let Expr::Const(Constant::Float {
                    ty: ScalarType::F32,
                    value,
                }) = &wide.expr
            {
                let value = *value as f32;
                if value.is_finite() && value >= low as f32 && value < high as f32 {
                    let result = Val {
                        expr: convert_with(
                            expr::lit_int(ScalarType::I32, value.floor() as i128),
                            target.scalar(),
                            StorePolicy::Plain,
                        ),
                        carrier: target,
                    };
                    return self.store_place(destination, result, RangeCheck::Required);
                }
            }
            let input = self.bind(wide).expr;
            if proven {
                let narrowed = Expr::Convert {
                    value: Box::new(expr::math1(MathFn::Floor, input)),
                    to: ScalarType::I32,
                    policy: StorePolicy::Plain,
                    rounding: Rounding::TowardZero,
                };
                return self.store_place(
                    destination,
                    Val {
                        expr: convert_with(narrowed, target.scalar(), StorePolicy::Plain),
                        carrier: target,
                    },
                    RangeCheck::Required,
                );
            }
            let fits = expr::and(
                expr::ge(input.clone(), flit(low)),
                expr::lt(input.clone(), flit(high)),
            );
            let narrowed = Expr::Convert {
                value: Box::new(expr::math1(MathFn::Floor, input)),
                to: ScalarType::I32,
                policy: StorePolicy::Saturating,
                rounding: Rounding::TowardZero,
            };
            let fallback_fits = match recovery {
                MirOperand::Constant(MirConstant::Int(value)) => i32::try_from(*value).is_ok(),
                MirOperand::Place(place)
                    if place.projections.is_empty()
                        && matches!(place.base, radix_mir::MirPlaceBase::Local(id)
                            if !self.function().params.iter().any(|p| p.local == id)) =>
                {
                    self.place_type(place)
                        .ok()
                        .and_then(|ty| plain_int_range(self.types(), ty))
                        .is_some_and(|(lo, hi)| lo >= i32::MIN as i128 && hi <= i32::MAX as i128)
                }
                _ => false,
            };
            let result = if fallback_fits {
                let fallback = match recovery {
                    MirOperand::Constant(MirConstant::Int(value)) => {
                        expr::lit_int(ScalarType::I32, i128::from(*value))
                    }
                    _ => {
                        let value = self.operand(recovery, Some(target))?;
                        convert_with(value.expr, ScalarType::I32, StorePolicy::Plain)
                    }
                };
                let selected = expr::select(fits, narrowed, fallback);
                convert_with(selected, target.scalar(), StorePolicy::Plain)
            } else {
                let fallback = self.operand(recovery, Some(target))?;
                if !fallback.carrier.is_int() {
                    return Err(internal("a recovery value that is not an integer"));
                }
                let fallback =
                    self.coerce_with(fallback, target, policy_of(self.types(), target_ty))?;
                let fallback = self.bind(Val {
                    expr: fallback,
                    carrier: target,
                });
                expr::select(
                    fits,
                    convert_with(narrowed, target.scalar(), StorePolicy::Plain),
                    fallback.expr,
                )
            };
            let result = Val {
                expr: result,
                carrier: target,
            };
            return self.store_place(destination, result, RangeCheck::Required);
        }
        let rounded = self.round_float_val(wide, float_ty, mode);
        let fits = expr::and(
            expr::ge(rounded.expr.clone(), flit(low)),
            expr::lt(rounded.expr.clone(), flit(high)),
        );
        match recovery {
            None => self.store_guarded_float_to_int(destination, rounded, target, fits, fault_code),
            Some(recovery) => self.store_recovered_float_to_int(
                destination,
                target_ty,
                rounded,
                target,
                fits,
                recovery,
            ),
        }
    }

    pub(super) fn round_float_val(
        &mut self,
        wide: Val,
        float_ty: ScalarType,
        mode: RoundMode,
    ) -> Val {
        let float = |value: f64| {
            Expr::Const(Constant::Float {
                ty: float_ty,
                value,
            })
        };
        let rounded = match mode {
            RoundMode::Floor => expr::math1(MathFn::Floor, wide.expr),
            RoundMode::Ceil => expr::math1(MathFn::Ceil, wide.expr),
            RoundMode::Trunc => expr::math1(MathFn::Trunc, wide.expr),
            RoundMode::HalfEven => {
                // Round to nearest integer, ties to even: compute f = floor(x)
                // and frac = x - f; ties (frac == 0.5) keep f when f is even
                // (f - 2 * floor(f * 0.5) == 0) and take f + 1 otherwise.
                // Non-finite inputs yield NaN frac and fall through to x so the
                // bounds check below faults/recovers identically.
                let x = self.bind(wide.clone()).expr;
                let f = self
                    .bind(Val {
                        expr: expr::math1(MathFn::Floor, x.clone()),
                        carrier: wide.carrier,
                    })
                    .expr;
                let frac = self
                    .bind(Val {
                        expr: expr::sub(x.clone(), f.clone()),
                        carrier: wide.carrier,
                    })
                    .expr;
                let up = expr::add(f.clone(), float(1.0));
                let half_f = expr::math1(MathFn::Floor, expr::mul(f.clone(), float(0.5)));
                let is_even = expr::eq(
                    expr::sub(f.clone(), expr::mul(float(2.0), half_f)),
                    float(0.0),
                );
                let tie = expr::select(is_even, f.clone(), up.clone());
                let rounded = self
                    .bind(Val {
                        expr: expr::select(
                            expr::lt(frac.clone(), float(0.5)),
                            f,
                            expr::select(
                                expr::gt(frac.clone(), float(0.5)),
                                up,
                                expr::select(expr::eq(frac, float(0.5)), tie, x.clone()),
                            ),
                        ),
                        carrier: wide.carrier,
                    })
                    .expr;
                // Preserve `-0.0` when negative fractions in `[-0.5, -0.0]` round to zero.
                let (bits_ty, sign_mask) = match float_ty {
                    ScalarType::F32 => (ScalarType::U32, 0x8000_0000_i128),
                    _ => (ScalarType::U64, 0x8000_0000_0000_0000_u64 as i128),
                };
                let signed_zero = expr::bitcast(
                    expr::bit_and(expr::bitcast(x, bits_ty), expr::lit_int(bits_ty, sign_mask)),
                    float_ty,
                );
                expr::select(expr::eq(rounded.clone(), float(0.0)), signed_zero, rounded)
            }
        };
        self.bind(Val {
            expr: rounded,
            carrier: wide.carrier,
        })
    }

    fn store_guarded_float_to_int(
        &mut self,
        destination: &MirPlace,
        rounded: Val,
        target: Carrier,
        fits: Expr,
        fault_code: u32,
    ) -> Result<(), LowerError> {
        // The integer conversion is guarded by the float-carrier range
        // fault. Only this guarded path may shadow the int slot with its
        // rounded float value for a later int-to-float read.
        self.fault_with(Expr::Unary(UnaryOp::Not, Box::new(fits)), fault_code, None);
        let rounded_value = rounded.expr.clone();
        let rounded_carrier = rounded.carrier;
        let converted = self.bind(Val {
            expr: Expr::Convert {
                value: Box::new(rounded.expr),
                to: target.scalar(),
                policy: StorePolicy::Saturating,
                rounding: Rounding::TowardZero,
            },
            carrier: target,
        });
        self.store_place(destination, converted, RangeCheck::Required)?;
        if destination.projections.is_empty()
            && let (Expr::Var(rounded_var), Ok((slot, _))) =
                (rounded_value, self.slot_of(destination))
            && let Some((slot_var, _)) = self.scalars.slots.get(&slot).copied()
        {
            let shadow = self.declare_var(rounded_carrier);
            self.push(Stmt::Assign {
                var: shadow,
                value: Expr::Var(rounded_var),
            });
            self.facts
                .rounded_shadows
                .insert(slot_var, (shadow, rounded_carrier.scalar()));
        }
        Ok(())
    }

    fn store_recovered_float_to_int(
        &mut self,
        destination: &MirPlace,
        target_ty: MirType,
        rounded: Val,
        target: Carrier,
        fits: Expr,
        recovery: &MirOperand,
    ) -> Result<(), LowerError> {
        let fallback = self.operand(recovery, Some(target))?;
        if !fallback.carrier.is_int() {
            return Err(internal("a recovery value that is not an integer"));
        }
        let fallback_expr =
            self.coerce_with(fallback, target, policy_of(self.types(), target_ty))?;
        let fallback = self.bind(Val {
            expr: fallback_expr,
            carrier: target,
        });
        let result = self.declare_var(target);
        let in_range = vec![Stmt::Assign {
            var: result,
            value: Expr::Convert {
                value: Box::new(rounded.expr),
                to: target.scalar(),
                policy: StorePolicy::Saturating,
                rounding: Rounding::TowardZero,
            },
        }];
        let out_of_range = vec![Stmt::Assign {
            var: result,
            value: fallback.expr,
        }];
        self.push(Stmt::If {
            cond: fits,
            then_block: in_range,
            else_block: out_of_range,
        });
        self.store_place(
            destination,
            Val {
                expr: Expr::Var(result),
                carrier: target,
            },
            RangeCheck::Required,
        )
    }

    /// The rounding a conversion's `via` names, or `None` when it names none (the
    /// caller applies its own family's default). A hint that cannot be read
    /// because the program's names are missing is refused, not guessed at.
    pub(super) fn rounding_mode(&self, params: &[Symbol]) -> Result<Option<RoundMode>, LowerError> {
        if params.is_empty() {
            return Ok(None);
        }
        let Some(interner) = self.interner() else {
            return Err(internal("a conversion hint without the program's names"));
        };
        Ok(params
            .iter()
            .find_map(|param| match interner.resolve(*param) {
                "floor" => Some(RoundMode::Floor),
                "ceil" => Some(RoundMode::Ceil),
                "half_even" => Some(RoundMode::HalfEven),
                "trunc" => Some(RoundMode::Trunc),
                _ => None,
            }))
    }
}
