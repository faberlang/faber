//! Width and policy at the store: integer fitting, float cells, `bf16`, and
//! `Convert`. The meaning is `radix_kir::semantics`; no arithmetic node
//! clamps, wraps or traps, so everything here runs only at a store or a
//! conversion.

use super::lane::Lane;
use super::values::{Val, bits_mask, is_bits, is_integer, is_u64, scalar_carrier};
use super::{internal, not_yet};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use radix_kir::ir::{Rounding, StorePolicy};
use radix_kir::printer::PrintError;
use radix_kir::semantics::integer_range;
use radix_kir::types::ScalarType;

impl Lane<'_, '_> {
    /// The exact integer `x` landed in integer type `to` under `policy`: in
    /// range, or clamped (saturating), reduced (wrapping), or a fatal status
    /// (trapping, and a plain store that does not fit).
    pub fn fit_integer(&mut self, x: Value, to: ScalarType, policy: StorePolicy) -> Value {
        self.fit_from(x, ScalarType::I64, to, policy)
    }

    /// As [`Self::fit_integer`] for an exact integer of type `from`: a `u64`
    /// is the unsigned pattern, so a pattern with its top bit set is a value
    /// above every signed range.
    pub fn fit_from(
        &mut self,
        x: Value,
        from: ScalarType,
        to: ScalarType,
        policy: StorePolicy,
    ) -> Value {
        let Some((low, high)) = integer_range(to) else {
            return x;
        };
        if is_u64(from) && to != ScalarType::U64 {
            // A top-bit pattern is at least 2^63: out of every other range.
            let zero = self.b.ins().iconst(types::I64, 0);
            let huge = self.b.ins().icmp(IntCC::SignedLessThan, x, zero);
            return match policy {
                // The low bits are the residue, whatever the width.
                StorePolicy::Wrapping => self.fit_from(x, ScalarType::I64, to, policy),
                StorePolicy::Saturating => {
                    let clamped = self.fit_from(x, ScalarType::I64, to, policy);
                    let top = i64::try_from(high).unwrap_or(i64::MAX);
                    let top = self.b.ins().iconst(types::I64, top);
                    self.b.ins().select(huge, top, clamped)
                }
                StorePolicy::Plain | StorePolicy::Trapping => {
                    self.fatal_if(huge, self.fatal_arith);
                    self.fit_from(x, ScalarType::I64, to, policy)
                }
            };
        }
        if to == ScalarType::I64 {
            return x;
        }
        if to == ScalarType::U64 {
            return if is_u64(from) {
                x
            } else {
                self.fit_u64(x, policy)
            };
        }
        let (Ok(low), Ok(high)) = (i64::try_from(low), i64::try_from(high)) else {
            return x;
        };
        match policy {
            StorePolicy::Saturating => {
                let low_value = self.b.ins().iconst(types::I64, low);
                let high_value = self.b.ins().iconst(types::I64, high);
                let clamped = self.b.ins().smin(x, high_value);
                self.b.ins().smax(clamped, low_value)
            }
            StorePolicy::Wrapping => {
                let narrow = match to.size_bytes() {
                    1 => types::I8,
                    2 => types::I16,
                    _ => types::I32,
                };
                let reduced = self.b.ins().ireduce(narrow, x);
                if low < 0 {
                    self.b.ins().sextend(types::I64, reduced)
                } else {
                    self.b.ins().uextend(types::I64, reduced)
                }
            }
            StorePolicy::Plain | StorePolicy::Trapping => {
                let low_value = self.b.ins().iconst(types::I64, low);
                let high_value = self.b.ins().iconst(types::I64, high);
                let under = self.b.ins().icmp(IntCC::SignedLessThan, x, low_value);
                let over = self.b.ins().icmp(IntCC::SignedGreaterThan, x, high_value);
                let out = self.b.ins().bor(under, over);
                self.fatal_if(out, self.fatal_arith);
                x
            }
        }
    }

    /// The exact signed integer `x` as a `u64`: a negative value is clamped
    /// (saturating), reduced to its residue (wrapping) or a fatal status.
    fn fit_u64(&mut self, x: Value, policy: StorePolicy) -> Value {
        let zero = self.b.ins().iconst(types::I64, 0);
        if policy == StorePolicy::Saturating {
            return self.b.ins().smax(x, zero);
        }
        if policy == StorePolicy::Wrapping {
            return x;
        }
        let negative = self.b.ins().icmp(IntCC::SignedLessThan, x, zero);
        self.fatal_if(negative, self.fatal_arith);
        x
    }

    /// A float of precision `from` as precision `to` (nearest even).
    pub fn float_as(&mut self, x: Value, from: ScalarType, to: ScalarType) -> Value {
        match (from, to) {
            (ScalarType::F32, ScalarType::F64) => self.b.ins().fpromote(types::F64, x),
            (ScalarType::F64, ScalarType::F32) => self.b.ins().fdemote(types::F32, x),
            _ => x,
        }
    }

    /// A fatal arithmetic status unless the float `x` of precision `ty` is
    /// finite (the trapping float policy; NaN is not finite).
    pub fn require_finite(&mut self, x: Value, ty: ScalarType) {
        let magnitude = self.b.ins().fabs(x);
        let infinity = if ty == ScalarType::F32 {
            self.b.ins().f32const(f32::INFINITY)
        } else {
            self.b.ins().f64const(f64::INFINITY)
        };
        let finite = self.b.ins().fcmp(FloatCC::LessThan, magnitude, infinity);
        let not_finite = self.b.ins().bxor_imm_s(finite, 1);
        self.fatal_if(not_finite, self.fatal_arith);
    }

    /// `f32` to `bf16` bits (in an `i32`): a NaN stays a quiet NaN of its
    /// sign, nearest-even carries into the exponent.
    fn bf16_bits(&mut self, x: Value, rounding: Rounding) -> Value {
        let bits = self.b.ins().bitcast(types::I32, MemFlagsData::new(), x);
        let high = self.b.ins().ushr_imm_u(bits, 16);
        let rounded = match rounding {
            Rounding::TowardZero => high,
            Rounding::NearestEven => {
                let odd = self.b.ins().band_imm_s(high, 1);
                let half = self.b.ins().iadd_imm_s(odd, 0x7fff);
                let sum = self.b.ins().iadd(bits, half);
                self.b.ins().ushr_imm_u(sum, 16)
            }
        };
        let nan = self.b.ins().fcmp(FloatCC::Unordered, x, x);
        let quiet = self.b.ins().bor_imm_s(high, 0x40);
        self.b.ins().select(nan, quiet, rounded)
    }

    /// `Convert { value, to, policy, rounding }`.
    pub fn convert(
        &mut self,
        value: Val,
        to: ScalarType,
        policy: StorePolicy,
        rounding: Rounding,
    ) -> Result<Val, PrintError> {
        let Some(from) = value.scalar_type() else {
            return Err(internal("a conversion of a value that is not a scalar"));
        };
        scalar_carrier(to)?;
        let x = value.one();
        if is_bits(to) {
            return if from == to {
                Ok(value)
            } else {
                Err(not_yet(
                    "a conversion between raw bits and numbers or widths",
                ))
            };
        }
        if policy == StorePolicy::Wrapping && to.is_float() {
            return Err(internal("a wrapping conversion to a float"));
        }
        if is_integer(to) {
            return if is_integer(from) {
                Ok(Val::int(to, self.fit_from(x, from, to, policy)))
            } else if from.is_float() {
                self.float_to_integer(x, from, to, policy)
            } else {
                Err(not_yet("a conversion of this type to an integer"))
            };
        }
        // A float destination.
        if rounding == Rounding::TowardZero {
            return Err(not_yet("a toward_zero conversion to a float"));
        }
        let landed = if is_u64(from) {
            self.b.ins().fcvt_from_uint(float_carrier(to), x)
        } else if is_integer(from) {
            self.b.ins().fcvt_from_sint(float_carrier(to), x)
        } else if from.is_float() {
            self.float_as(x, from, to)
        } else {
            return Err(not_yet("a conversion of this type to a float"));
        };
        if policy == StorePolicy::Trapping {
            self.require_finite(landed, to);
        }
        Ok(Val::scalar(to, landed))
    }

    /// A float truncated toward zero into integer type `to`.
    fn float_to_integer(
        &mut self,
        x: Value,
        from: ScalarType,
        to: ScalarType,
        policy: StorePolicy,
    ) -> Result<Val, PrintError> {
        let wide = self.float_as(x, from, ScalarType::F64);
        if policy == StorePolicy::Saturating {
            // NaN converts to zero and an infinity to the bound.
            if is_u64(to) {
                return Ok(Val::int(
                    to,
                    self.b.ins().fcvt_to_uint_sat(types::I64, wide),
                ));
            }
            let saturated = self.b.ins().fcvt_to_sint_sat(types::I64, wide);
            return Ok(Val::int(to, self.fit_integer(saturated, to, policy)));
        }
        // Wrapping reduces the exact truncated value, which must be exact in
        // the 64-bit carrier; every other policy bounds it by the type.
        let Some((low, above)) = float_range(to, policy == StorePolicy::Wrapping) else {
            return Err(internal("a conversion to a non-integer"));
        };
        let truncated = self.b.ins().trunc(wide);
        let low_float = self.b.ins().f64const(low);
        let above_float = self.b.ins().f64const(above);
        let at_least = self
            .b
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, truncated, low_float);
        let below = self.b.ins().fcmp(FloatCC::LessThan, truncated, above_float);
        let fits = self.b.ins().band(at_least, below);
        let out = self.b.ins().bxor_imm_s(fits, 1);
        self.fatal_if(out, self.fatal_arith);
        let exact = if is_u64(to) && policy != StorePolicy::Wrapping {
            self.b.ins().fcvt_to_uint_sat(types::I64, truncated)
        } else if policy == StorePolicy::Wrapping {
            // From 2^63 up to 2^64 the word is the unsigned conversion's: the
            // same 64 bits two's complement reads as the wrapped value.
            let high = self.b.ins().fcvt_to_uint_sat(types::I64, truncated);
            let low = self.b.ins().fcvt_to_sint_sat(types::I64, truncated);
            let two_63 = self.b.ins().f64const(TWO_63);
            let from_two_63 = self
                .b
                .ins()
                .fcmp(FloatCC::GreaterThanOrEqual, truncated, two_63);
            self.b.ins().select(from_two_63, high, low)
        } else {
            self.b.ins().fcvt_to_sint_sat(types::I64, truncated)
        };
        let landed = if policy == StorePolicy::Wrapping {
            self.fit_integer(exact, to, policy)
        } else {
            exact
        };
        Ok(Val::int(to, landed))
    }
}

const TWO_63: f64 = 9_223_372_036_854_775_808.0;

/// The integer range of `to` as floats: the lowest value, and the first value
/// above the highest (both exact powers of two or zero). A wrapping conversion
/// is bounded by the 64-bit word instead: from `-2^63` to below `2^64`.
fn float_range(to: ScalarType, carrier: bool) -> Option<(f64, f64)> {
    if carrier {
        return Some((-TWO_63, 2.0 * TWO_63));
    }
    Some(match to {
        ScalarType::I8 => (-128.0, 128.0),
        ScalarType::I16 => (-32_768.0, 32_768.0),
        ScalarType::I32 => (-2_147_483_648.0, 2_147_483_648.0),
        ScalarType::I64 => (-TWO_63, TWO_63),
        ScalarType::U8 => (0.0, 256.0),
        ScalarType::U16 => (0.0, 65_536.0),
        ScalarType::U32 => (0.0, 4_294_967_296.0),
        ScalarType::U64 => (0.0, 2.0 * TWO_63),
        _ => return None,
    })
}

/// The raw cell value of a float (or `bf16`) cell receiving `value`.
pub(super) fn cell_float(
    lane: &mut Lane<'_, '_>,
    value: &Val,
    cell: ScalarType,
    policy: StorePolicy,
) -> Result<Value, PrintError> {
    let Some(source) = value.scalar_type().filter(|ty| ty.is_float()) else {
        return Err(internal("a store that crosses number families"));
    };
    if policy == StorePolicy::Wrapping {
        return Err(internal("a wrapping store into a float cell"));
    }
    let x = value.one();
    if cell == ScalarType::Bf16 {
        if source != ScalarType::F32 {
            return Err(not_yet(
                "a store of f64 into a bf16 cell (convert to f32 first)",
            ));
        }
        let bits = lane.bf16_bits(x, Rounding::NearestEven);
        if policy == StorePolicy::Trapping {
            let widened = lane.b.ins().ishl_imm_u(bits, 16);
            let widened = lane
                .b
                .ins()
                .bitcast(types::F32, MemFlagsData::new(), widened);
            lane.require_finite(widened, ScalarType::F32);
        }
        return Ok(lane.b.ins().ireduce(types::I16, bits));
    }
    let landed = lane.float_as(x, source, cell);
    if policy == StorePolicy::Trapping {
        lane.require_finite(landed, cell);
    }
    Ok(landed)
}

/// The Cranelift float type of `f32` or `f64`.
pub(super) fn float_carrier(ty: ScalarType) -> types::Type {
    if ty == ScalarType::F32 {
        types::F32
    } else {
        types::F64
    }
}

/// The mask of a raw-bits value.
pub(super) fn mask_bits(lane: &mut Lane<'_, '_>, value: Value, ty: ScalarType) -> Value {
    let mask = bits_mask(ty);
    if mask == -1 {
        return value;
    }
    lane.b.ins().band_imm_s(value, mask)
}
