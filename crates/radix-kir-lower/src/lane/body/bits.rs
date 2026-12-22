//! Raw bits (`b8`, `b16`, `b32`, `b64`) in a lane kernel body.
//!
//! Raw bits are their own domain: exactly `N` bits, no arithmetic, no mixing
//! with numbers. A bit operation acts at the type's width every time. A slot of
//! raw bits is the unsigned carrier ([`Carrier::UInt`]) whose value is always
//! below `2^N`, and each operation here keeps it there:
//!
//! * `∧ ∨ ⊻` of two such values are in range already;
//! * `∼` is the exclusive-or with the width's mask, which flips exactly `N`
//!   bits;
//! * a left shift is the 64-bit ring shift (a count of 64 or more gives zero)
//!   masked to `N` bits, so a bit shifted past the top is dropped and a shift
//!   by `N` or more gives zeros; a right shift is the unsigned shift, zero for
//!   a count of `N` or more;
//! * a negative shift count is a fatal arithmetic fault;
//! * ordering is the unsigned compare of the carrier, the bit pattern read as
//!   unsigned.
//!
//! A number converted to raw bits must fit the width (an unsigned value past
//! `2^N` is a fatal arithmetic fault; a modular word reduces to the width).
//!
//! Conversions are the explicit `↦` only and keep the pattern: a same-width
//! integer (a signed one is its two's-complement pattern), and the float of the
//! same width through KIR's `Bitcast` (`f32` and `b32`, `f64` and `b64`) or
//! `FloatFromBits` / `FloatToBits` (`f16` / `bf16` and `b16`). The supported
//! Parameterized floats retain their raw encoding in an unsigned lane slot.

use super::{Body, Carrier, Val, convert, convert_with, int_const, resolve, uint_const};
use crate::LowerError;
use crate::lane::types::{impossible, not_yet};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, Constant, FloatBits, StorePolicy};
use radix_kir::{Expr, ScalarType};
use radix_mir::{MirBinOp, MirConversion, MirPlace};
use radix_types::{NumericWidth, Primitive, Type};

/// The mask of the low `width` bits.
fn mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// The width and signedness of a fixed integer type, `int` included.
fn integer_shape(ty: &Type) -> Option<(u32, bool)> {
    let width = match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => return Some((64, true)),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => width,
        _ => return None,
    };
    Some(match width {
        NumericWidth::I8 => (8, true),
        NumericWidth::I16 => (16, true),
        NumericWidth::I32 => (32, true),
        NumericWidth::I64 => (64, true),
        NumericWidth::U8 => (8, false),
        NumericWidth::U16 => (16, false),
        NumericWidth::U32 => (32, false),
        NumericWidth::U64 => (64, false),
        NumericWidth::SignedBits(bits) => (u32::from(*bits), true),
        NumericWidth::UnsignedBits(bits) => (u32::from(*bits), false),
        _ => return None,
    })
}

impl Body<'_> {
    /// `a op b` where the result is raw bits of `width` bits.
    pub(super) fn bits_binary(
        &mut self,
        op: MirBinOp,
        a: Val,
        b: Val,
        width: u32,
    ) -> Result<Val, LowerError> {
        let word = |this: &mut Self, value: Val| -> Result<Expr, LowerError> {
            this.coerce(value, Carrier::UInt)
        };
        let expr = match op {
            MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
                let (a, b) = (word(self, a)?, word(self, b)?);
                let arith = match op {
                    MirBinOp::BitAnd => ArithOp::BitAnd,
                    MirBinOp::BitOr => ArithOp::BitOr,
                    _ => ArithOp::BitXor,
                };
                Expr::arith(arith, a, b)
            }
            MirBinOp::Shl | MirBinOp::Shr => {
                // A negative count is an error; a count the source states as a
                // non-negative literal needs no check.
                if b.carrier == Carrier::Int
                    && !matches!(&b.expr, Expr::Const(Constant::Int { value, .. }) if *value >= 0)
                {
                    let count = self.bind(b.clone());
                    self.fault_if(expr::lt(count.expr.clone(), int_const(0)));
                    let (a, count) = (word(self, a)?, word(self, count)?);
                    return Ok(self.bits_shift(op, a, count, width));
                }
                let (a, count) = (word(self, a)?, word(self, b)?);
                return Ok(self.bits_shift(op, a, count, width));
            }
            other => return Err(not_yet(format!("the raw-bits operation {other:?}"))),
        };
        Ok(Val {
            expr,
            carrier: Carrier::UInt,
        })
    }

    fn bits_shift(&mut self, op: MirBinOp, value: Expr, count: Expr, width: u32) -> Val {
        let expr = if op == MirBinOp::Shr {
            // The unsigned shift: zero for a count of the width or more.
            Expr::arith(ArithOp::Shr, value, count)
        } else {
            let moved = Expr::arith(ArithOp::WrapShl, value, count);
            if width >= 64 {
                // The ring shift is a signed 64-bit word: read it back as the
                // unsigned pattern the carrier holds (bit 63 set is `2^63`
                // and more, never a negative number).
                convert_with(moved, ScalarType::U64, StorePolicy::Wrapping)
            } else {
                Expr::arith(ArithOp::BitAnd, moved, uint_const(mask(width)))
            }
        };
        Val {
            expr,
            carrier: Carrier::UInt,
        }
    }

    /// `∼ value` of raw bits: exactly `width` bits flip.
    pub(super) fn bits_not(&self, value: Val, width: u32) -> Val {
        Val {
            expr: Expr::arith(ArithOp::BitXor, value.expr, uint_const(mask(width))),
            carrier: Carrier::UInt,
        }
    }

    /// An explicit conversion of which one side is raw bits.
    pub(super) fn bits_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        value: Val,
    ) -> Result<(), LowerError> {
        let source = self
            .types()
            .get(resolve(self.types(), conversion.source_ty));
        let target = self
            .types()
            .get(resolve(self.types(), conversion.target_ty));
        let result = match (source, target) {
            (Type::Bits(from), Type::Bits(to)) if from == to => value,
            (Type::Bits(from), Type::SizedNumeric(Primitive::Float, width)) => {
                match (from.bits(), width) {
                    (16, NumericWidth::F16) => Val {
                        expr: expr::float_from_bits(
                            convert(value.expr, ScalarType::U32),
                            FloatBits::Half,
                        ),
                        carrier: Carrier::F32,
                    },
                    (16, NumericWidth::BF16) => Val {
                        expr: expr::float_from_bits(
                            convert(value.expr, ScalarType::U32),
                            FloatBits::Brain,
                        ),
                        carrier: Carrier::F32,
                    },
                    (32, NumericWidth::F32) => Val {
                        expr: expr::bitcast(convert(value.expr, ScalarType::U32), ScalarType::F32),
                        carrier: Carrier::F32,
                    },
                    (64, NumericWidth::F64) => Val {
                        expr: expr::bitcast(value.expr, ScalarType::F64),
                        carrier: Carrier::F64,
                    },
                    (bits, NumericWidth::FloatBits(format))
                        if u32::from(format.total_bits()) == bits =>
                    {
                        if super::super::types::param_float_format(
                            self.types(),
                            conversion.target_ty,
                        )
                        .is_none()
                        {
                            return Err(not_yet(format!(
                                "raw bits read as parameterized float {format:?}"
                            )));
                        }
                        value
                    }
                    _ => {
                        // language: raw bits convert to and from a float of the same width only
                        return Err(impossible(format!(
                            "raw bits of {} bits read as {width:?}",
                            from.bits()
                        )));
                    }
                }
            }
            (Type::Bits(from), other) => {
                let Some((width, signed)) = integer_shape(other) else {
                    return Err(not_yet(format!("raw bits converted to {other:?}")));
                };
                if width != from.bits() {
                    // language: raw bits convert to and from an integer of the same width only
                    return Err(impossible(
                        "raw bits converted to an integer of another width",
                    ));
                }
                if signed {
                    self.pattern_as_signed(value, width)
                } else if width < 64 {
                    // Below 64 bits the pattern is an exact `i64` value, the carrier a
                    // narrower integer cell is stored from.
                    Val {
                        expr: convert(value.expr, ScalarType::I64),
                        carrier: Carrier::Int,
                    }
                } else {
                    value
                }
            }
            (Type::SizedNumeric(Primitive::Float, width), Type::Bits(to)) => {
                match (width, to.bits()) {
                    (NumericWidth::F16, 16) => {
                        let value = self.coerce(value, Carrier::F32)?;
                        Val {
                            expr: convert(
                                expr::float_to_bits(value, FloatBits::Half),
                                ScalarType::U64,
                            ),
                            carrier: Carrier::UInt,
                        }
                    }
                    (NumericWidth::BF16, 16) => {
                        let value = self.coerce(value, Carrier::F32)?;
                        Val {
                            expr: convert(
                                expr::float_to_bits(value, FloatBits::Brain),
                                ScalarType::U64,
                            ),
                            carrier: Carrier::UInt,
                        }
                    }
                    (NumericWidth::F32, 32) => {
                        let value = self.coerce(value, Carrier::F32)?;
                        Val {
                            expr: convert(expr::bitcast(value, ScalarType::U32), ScalarType::U64),
                            carrier: Carrier::UInt,
                        }
                    }
                    (NumericWidth::F64, 64) => {
                        let value = self.coerce(value, Carrier::F64)?;
                        Val {
                            expr: expr::bitcast(value, ScalarType::U64),
                            carrier: Carrier::UInt,
                        }
                    }
                    (NumericWidth::FloatBits(format), bits)
                        if u32::from(format.total_bits()) == bits =>
                    {
                        if super::super::types::param_float_format(
                            self.types(),
                            conversion.source_ty,
                        )
                        .is_none()
                        {
                            return Err(not_yet(format!(
                                "parameterized float {format:?} read as raw bits"
                            )));
                        }
                        value
                    }
                    _ => {
                        // language: raw bits convert to and from a float of the same width only
                        return Err(impossible(format!(
                            "{width:?} read as raw bits of {} bits",
                            to.bits()
                        )));
                    }
                }
            }
            (other, Type::Bits(to)) => {
                let Some((width, signed)) = integer_shape(other) else {
                    return Err(not_yet(format!("{other:?} converted to raw bits")));
                };
                if width != to.bits() {
                    // language: raw bits convert to and from an integer of the same width only
                    return Err(impossible(
                        "an integer converted to raw bits of another width",
                    ));
                }
                if signed {
                    self.signed_as_pattern(value, width)?
                } else {
                    // Converting a number converts its value, so it must fit the
                    // width: an unsigned value past `2^width` (an intermediate
                    // that was never stored) is not a pattern of this type, and
                    // would break the carrier's invariant of staying below it.
                    // A modular word is a ring reduced where it lands, here
                    // the raw bits of its own width.
                    let word = self.coerce(value, Carrier::UInt)?;
                    let word = self.bind(Val {
                        expr: word,
                        carrier: Carrier::UInt,
                    });
                    if width >= 64 {
                        word
                    } else if matches!(other, Type::ModularWord(_)) {
                        Val {
                            expr: Expr::arith(ArithOp::BitAnd, word.expr, uint_const(mask(width))),
                            carrier: Carrier::UInt,
                        }
                    } else {
                        self.fault_if(expr::ge(word.expr.clone(), uint_const(1u64 << width)));
                        word
                    }
                }
            }
            (from, to) => {
                return Err(not_yet(format!(
                    "a conversion from {from:?} to {to:?} of raw bits"
                )));
            }
        };
        let result = self.bind(result);
        self.store_place(destination, result, super::RangeCheck::Required)
    }

    /// The `width`-bit pattern `value` (below `2^width`) read as a two's
    /// complement integer.
    pub(super) fn pattern_as_signed(&mut self, value: Val, width: u32) -> Val {
        if width == 64 {
            return Val {
                expr: convert_with(value.expr, ScalarType::I64, StorePolicy::Wrapping),
                carrier: Carrier::Int,
            };
        }
        let plain = self.bind(Val {
            expr: convert(value.expr, ScalarType::I64),
            carrier: Carrier::Int,
        });
        let half = int_const(1i64 << (width - 1));
        // Subtract `half` twice instead of `1i64 << width` so `width == 63` does not
        // overflow the signed 64-bit literal.
        let negative = expr::sub(expr::sub(plain.expr.clone(), half.clone()), half.clone());
        Val {
            expr: expr::select(expr::ge(plain.expr.clone(), half), negative, plain.expr),
            carrier: Carrier::Int,
        }
    }

    /// The `width`-bit two's complement pattern of the integer `value`.
    pub(super) fn signed_as_pattern(&mut self, value: Val, width: u32) -> Result<Val, LowerError> {
        if width == 64 {
            return Ok(Val {
                expr: convert_with(
                    self.coerce(value, Carrier::Int)?,
                    ScalarType::U64,
                    StorePolicy::Wrapping,
                ),
                carrier: Carrier::UInt,
            });
        }
        let signed = self.coerce(value, Carrier::Int)?;
        let low = Expr::arith(ArithOp::BitAnd, signed, int_const(mask(width) as i64));
        Ok(Val {
            expr: convert(low, ScalarType::U64),
            carrier: Carrier::UInt,
        })
    }
}
