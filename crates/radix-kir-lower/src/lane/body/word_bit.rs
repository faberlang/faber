//! Portable KIR lowering for `MirIntrinsic::WordBit(WordBitOp)` inside lane kernels.
//!
//! Uses exact portable integer/bit KIR primitives (`BitAnd`, `BitOr`, `BitXor`, `Shr`, `WrapShl`,
//! `Add`, `Sub`, `Rem`, `Select`) so every KIR backend (Metal, CUDA/PTX, AMD/LLVM, CPU-KIR) gets
//! faithful logical-`W`-bit semantics for `1 <= W <= 64` without backend-specific string matches
//! or undefined shift-by-64 behavior.

use super::{Body, Carrier, RangeCheck, Val, convert_with, int_const, resolve, uint_const};
use crate::LowerError;
use crate::lane::types::internal;
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, Constant, StorePolicy};
use radix_kir::{Expr, ScalarType};
use radix_mir::{MirOperand, MirPlace, MirType};
use radix_types::{NumericWidth, Primitive, Type, TypeTable, WordBitOp};

/// Low-`width` bit mask (`u64::MAX` for `width == 64`, avoiding `1u64 << 64`).
fn low_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// Extract `(logical_width, is_signed)` for an admitted single-word bit type.
pub(crate) fn word_bit_shape(types: &TypeTable, ty: MirType) -> Option<(u32, bool)> {
    match *types.get(resolve(types, ty)) {
        Type::SizedNumeric(Primitive::Int, width) => {
            let bits = width.int_bit_width()?;
            if !(1..=64).contains(&bits) || matches!(width, NumericWidth::SignedBits(1)) {
                return None;
            }
            let signed = matches!(
                width,
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::I64
                    | NumericWidth::SignedBits(_)
            );
            Some((u32::from(bits), signed))
        }
        Type::Bits(width) => {
            let bits = width.bits();
            (1..=64).contains(&bits).then_some((bits, false))
        }
        _ => None,
    }
}

fn u64_val(expr: Expr) -> Val {
    Val {
        expr,
        carrier: Carrier::UInt,
    }
}

/// Unsigned 64-bit left shift: `WrapShl` yields a signed 64-bit ring word in KIR's oracle,
/// so re-read it as an unsigned 64-bit pattern whenever bit 63 may be set.
fn wrap_shl_u64(value: Expr, count: Expr) -> Expr {
    convert_with(
        Expr::arith(ArithOp::WrapShl, value, count),
        ScalarType::U64,
        StorePolicy::Wrapping,
    )
}

/// Unsigned 32-bit left shift keeping the value non-negative with only 32-bit constants.
fn wrap_shl_u32(value: Expr, count: Expr) -> Expr {
    Expr::arith(
        ArithOp::BitAnd,
        Expr::arith(ArithOp::WrapShl, value, count),
        uint_const(0xFFFF_FFFF),
    )
}

impl Body<'_> {
    /// Emit portable SWAR population count for `width <= 32` using only 32-bit constants.
    fn emit_popcnt32(&mut self, x: Val) -> Val {
        let m1 = uint_const(0x5555_5555);
        let m2 = uint_const(0x3333_3333);
        let m4 = uint_const(0x0F0F_0F0F);

        let v0 = self.bind(u64_val(Expr::arith(
            ArithOp::Sub,
            x.expr.clone(),
            Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, x.expr, uint_const(1)),
                m1,
            ),
        )));
        let v1 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            Expr::arith(ArithOp::BitAnd, v0.expr.clone(), m2.clone()),
            Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, v0.expr, uint_const(2)),
                m2,
            ),
        )));
        let v2 = self.bind(u64_val(Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(
                ArithOp::Add,
                v1.expr.clone(),
                Expr::arith(ArithOp::Shr, v1.expr, uint_const(4)),
            ),
            m4,
        )));
        let v3 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            v2.expr.clone(),
            Expr::arith(ArithOp::Shr, v2.expr, uint_const(8)),
        )));
        let v4 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            v3.expr.clone(),
            Expr::arith(ArithOp::Shr, v3.expr, uint_const(16)),
        )));
        self.bind(u64_val(Expr::arith(
            ArithOp::BitAnd,
            v4.expr,
            uint_const(0x3F),
        )))
    }

    fn emit_popcnt(&mut self, x: Val, width: u32) -> Val {
        if width <= 32 {
            self.emit_popcnt32(x)
        } else {
            self.emit_popcnt64(x)
        }
    }

    /// Emit portable SWAR bit-reversal of the low 32 bits of `x` using only 32-bit constants.
    fn emit_bitrev32(&mut self, x: Val) -> Val {
        let mut v = x;
        for (shift, mask) in [
            (1u64, 0x5555_5555u64),
            (2, 0x3333_3333),
            (4, 0x0F0F_0F0F),
            (8, 0x00FF_00FF),
        ] {
            let hi = Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(shift)),
                uint_const(mask),
            );
            let lo = wrap_shl_u32(
                Expr::arith(ArithOp::BitAnd, v.expr, uint_const(mask)),
                uint_const(shift),
            );
            v = self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi, lo)));
        }
        let hi16 = Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(16)),
            uint_const(0x0000_FFFF),
        );
        let lo16 = wrap_shl_u32(
            Expr::arith(ArithOp::BitAnd, v.expr, uint_const(0x0000_FFFF)),
            uint_const(16),
        );
        self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi16, lo16)))
    }

    /// Emit portable SWAR byte-swap of the low 4 bytes of `x` using only 32-bit constants.
    fn emit_bswap32(&mut self, x: Val) -> Val {
        let hi8 = Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(ArithOp::Shr, x.expr.clone(), uint_const(8)),
            uint_const(0x00FF_00FF),
        );
        let lo8 = wrap_shl_u32(
            Expr::arith(ArithOp::BitAnd, x.expr, uint_const(0x00FF_00FF)),
            uint_const(8),
        );
        let v = self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi8, lo8)));
        let hi16 = Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(16)),
            uint_const(0x0000_FFFF),
        );
        let lo16 = wrap_shl_u32(
            Expr::arith(ArithOp::BitAnd, v.expr, uint_const(0x0000_FFFF)),
            uint_const(16),
        );
        self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi16, lo16)))
    }

    /// Emit portable 64-bit SWAR population count over an unsigned `Carrier::UInt` value `x`.
    fn emit_popcnt64(&mut self, x: Val) -> Val {
        let m1 = uint_const(0x5555_5555_5555_5555);
        let m2 = uint_const(0x3333_3333_3333_3333);
        let m4 = uint_const(0x0F0F_0F0F_0F0F_0F0F);

        let v0 = self.bind(u64_val(Expr::arith(
            ArithOp::Sub,
            x.expr.clone(),
            Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, x.expr, uint_const(1)),
                m1,
            ),
        )));
        let v1 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            Expr::arith(ArithOp::BitAnd, v0.expr.clone(), m2.clone()),
            Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, v0.expr, uint_const(2)),
                m2,
            ),
        )));
        let v2 = self.bind(u64_val(Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(
                ArithOp::Add,
                v1.expr.clone(),
                Expr::arith(ArithOp::Shr, v1.expr, uint_const(4)),
            ),
            m4,
        )));
        let v3 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            v2.expr.clone(),
            Expr::arith(ArithOp::Shr, v2.expr, uint_const(8)),
        )));
        let v4 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            v3.expr.clone(),
            Expr::arith(ArithOp::Shr, v3.expr, uint_const(16)),
        )));
        let v5 = self.bind(u64_val(Expr::arith(
            ArithOp::Add,
            v4.expr.clone(),
            Expr::arith(ArithOp::Shr, v4.expr, uint_const(32)),
        )));
        self.bind(u64_val(Expr::arith(
            ArithOp::BitAnd,
            v5.expr,
            uint_const(0x7F),
        )))
    }

    /// Emit portable SWAR bit-reversal of all 64 bits of `x: U64`.
    fn emit_bitrev64(&mut self, x: Val) -> Val {
        let mut v = x;
        for (shift, mask) in [
            (1u64, 0x5555_5555_5555_5555u64),
            (2, 0x3333_3333_3333_3333),
            (4, 0x0F0F_0F0F_0F0F_0F0F),
            (8, 0x00FF_00FF_00FF_00FF),
            (16, 0x0000_FFFF_0000_FFFF),
        ] {
            let hi = Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(shift)),
                uint_const(mask),
            );
            let lo = wrap_shl_u64(
                Expr::arith(ArithOp::BitAnd, v.expr, uint_const(mask)),
                uint_const(shift),
            );
            v = self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi, lo)));
        }
        let hi32 = Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(32));
        let lo32 = wrap_shl_u64(v.expr, uint_const(32));
        self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi32, lo32)))
    }

    /// Emit portable SWAR byte-swap of all 8 bytes of `x: U64`.
    fn emit_bswap64(&mut self, x: Val) -> Val {
        let mut v = x;
        for (shift, mask) in [
            (8u64, 0x00FF_00FF_00FF_00FFu64),
            (16, 0x0000_FFFF_0000_FFFF),
        ] {
            let hi = Expr::arith(
                ArithOp::BitAnd,
                Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(shift)),
                uint_const(mask),
            );
            let lo = wrap_shl_u64(
                Expr::arith(ArithOp::BitAnd, v.expr, uint_const(mask)),
                uint_const(shift),
            );
            v = self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi, lo)));
        }
        let hi32 = Expr::arith(ArithOp::Shr, v.expr.clone(), uint_const(32));
        let lo32 = wrap_shl_u64(v.expr, uint_const(32));
        self.bind(u64_val(Expr::arith(ArithOp::BitOr, hi32, lo32)))
    }

    /// Lower `MirIntrinsic::WordBit(op)` into portable KIR statements and store into `destination`.
    pub(super) fn word_bit(
        &mut self,
        destination: &MirPlace,
        op: WordBitOp,
        return_ty: MirType,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let (recv_op, rot_op) = match (op, args) {
            (WordBitOp::Rotl | WordBitOp::Rotr, [recv, rot]) => (recv, Some(rot)),
            (
                WordBitOp::Clz
                | WordBitOp::Ctz
                | WordBitOp::Ones
                | WordBitOp::Bswap
                | WordBitOp::Reverse,
                [recv],
            ) => (recv, None),
            _ => return Err(internal("word bit op with unexpected arity")),
        };

        let recv_ty = match recv_op {
            MirOperand::Place(place) => self.place_type(place).ok(),
            MirOperand::Temp(temp) => self.place_type(&MirPlace::temp(*temp)).ok(),
            _ => None,
        }
        .unwrap_or(return_ty);
        let (width, recv_signed) = word_bit_shape(self.types(), recv_ty)
            .or_else(|| word_bit_shape(self.types(), return_ty))
            .ok_or_else(|| internal("word bit op on non-single-word receiver"))?;

        let recv_val = self.operand(recv_op, None)?;
        let pattern = if recv_signed {
            let p = self.signed_as_pattern(recv_val, width)?;
            self.bind(p)
        } else {
            let raw = self.coerce(recv_val, Carrier::UInt)?;
            let masked = if width < 64 {
                Expr::arith(ArithOp::BitAnd, raw, uint_const(low_mask(width)))
            } else {
                raw
            };
            self.bind(u64_val(masked))
        };

        let unsigned_result = match op {
            WordBitOp::Ones => self.emit_popcnt(pattern, width),
            WordBitOp::Clz => {
                // Smear highest set bit downward within `width`, then `width - popcnt(y)`.
                let mut y = pattern;
                for shift in [1u64, 2, 4, 8, 16, 32] {
                    if shift < u64::from(width) {
                        let shifted = Expr::arith(ArithOp::Shr, y.expr.clone(), uint_const(shift));
                        y = self.bind(u64_val(Expr::arith(ArithOp::BitOr, y.expr, shifted)));
                    }
                }
                let set_bits = self.emit_popcnt(y, width);
                self.bind(u64_val(Expr::arith(
                    ArithOp::Sub,
                    uint_const(u64::from(width)),
                    set_bits.expr,
                )))
            }
            WordBitOp::Ctz => {
                // Smear lowest set bit upward within low `width` bits, then `width - popcnt(y)`.
                let mut y = pattern;
                let mask_val = low_mask(width);
                for shift in [1u64, 2, 4, 8, 16, 32] {
                    if shift < u64::from(width) {
                        let shifted = if width == 64 {
                            wrap_shl_u64(y.expr.clone(), uint_const(shift))
                        } else {
                            Expr::arith(ArithOp::WrapShl, y.expr.clone(), uint_const(shift))
                        };
                        let ored = Expr::arith(ArithOp::BitOr, y.expr, shifted);
                        let masked = if width < 64 {
                            Expr::arith(ArithOp::BitAnd, ored, uint_const(mask_val))
                        } else {
                            ored
                        };
                        y = self.bind(u64_val(masked));
                    }
                }
                let set_bits = self.emit_popcnt(y, width);
                self.bind(u64_val(Expr::arith(
                    ArithOp::Sub,
                    uint_const(u64::from(width)),
                    set_bits.expr,
                )))
            }
            WordBitOp::Bswap => {
                if width <= 32 {
                    let swapped = self.emit_bswap32(pattern);
                    if width == 32 {
                        swapped
                    } else {
                        self.bind(u64_val(Expr::arith(
                            ArithOp::Shr,
                            swapped.expr,
                            uint_const(u64::from(32 - width)),
                        )))
                    }
                } else {
                    let swapped = self.emit_bswap64(pattern);
                    if width == 64 {
                        swapped
                    } else {
                        self.bind(u64_val(Expr::arith(
                            ArithOp::Shr,
                            swapped.expr,
                            uint_const(u64::from(64 - width)),
                        )))
                    }
                }
            }
            WordBitOp::Reverse => {
                if width <= 32 {
                    let rev = self.emit_bitrev32(pattern);
                    if width == 32 {
                        rev
                    } else {
                        self.bind(u64_val(Expr::arith(
                            ArithOp::Shr,
                            rev.expr,
                            uint_const(u64::from(32 - width)),
                        )))
                    }
                } else {
                    let rev = self.emit_bitrev64(pattern);
                    if width == 64 {
                        rev
                    } else {
                        self.bind(u64_val(Expr::arith(
                            ArithOp::Shr,
                            rev.expr,
                            uint_const(u64::from(64 - width)),
                        )))
                    }
                }
            }
            WordBitOp::Rotl | WordBitOp::Rotr => {
                let rot_op = rot_op.ok_or_else(|| internal("rotate op missing shift operand"))?;
                let k_val = self.operand(rot_op, None)?;
                let k_u64 = if k_val.carrier == Carrier::Int
                    && !matches!(k_val.expr, Expr::Const(Constant::Int { value, .. }) if value >= 0)
                {
                    let bound_k = self.bind(k_val);
                    self.fault_if(expr::lt(bound_k.expr.clone(), int_const(0)));
                    self.coerce(bound_k, Carrier::UInt)?
                } else {
                    self.coerce(k_val, Carrier::UInt)?
                };
                if width == 1 {
                    pattern
                } else {
                    let r = if width.is_power_of_two() {
                        self.bind(u64_val(Expr::arith(
                            ArithOp::BitAnd,
                            k_u64,
                            uint_const(u64::from(width - 1)),
                        )))
                    } else {
                        self.bind(u64_val(Expr::arith(
                            ArithOp::Rem,
                            k_u64,
                            uint_const(u64::from(width)),
                        )))
                    };
                    let is_zero = expr::eq(r.expr.clone(), uint_const(0));
                    let inv_r =
                        Expr::arith(ArithOp::Sub, uint_const(u64::from(width)), r.expr.clone());
                    // Guard `inv_r` when `r == 0` so shift-by-64 is never evaluated on 64-bit targets.
                    let safe_inv =
                        self.bind(u64_val(expr::select(is_zero.clone(), uint_const(0), inv_r)));
                    let combined = if op == WordBitOp::Rotl {
                        let lo = if width == 64 {
                            wrap_shl_u64(pattern.expr.clone(), r.expr)
                        } else {
                            Expr::arith(ArithOp::WrapShl, pattern.expr.clone(), r.expr)
                        };
                        let hi = Expr::arith(ArithOp::Shr, pattern.expr.clone(), safe_inv.expr);
                        Expr::arith(ArithOp::BitOr, lo, hi)
                    } else {
                        let lo = Expr::arith(ArithOp::Shr, pattern.expr.clone(), r.expr);
                        let hi = if width == 64 {
                            wrap_shl_u64(pattern.expr.clone(), safe_inv.expr)
                        } else {
                            Expr::arith(ArithOp::WrapShl, pattern.expr.clone(), safe_inv.expr)
                        };
                        Expr::arith(ArithOp::BitOr, lo, hi)
                    };
                    let masked = if width < 64 {
                        Expr::arith(ArithOp::BitAnd, combined, uint_const(low_mask(width)))
                    } else {
                        combined
                    };
                    self.bind(u64_val(expr::select(is_zero, pattern.expr, masked)))
                }
            }
        };

        let (_, ret_signed) = word_bit_shape(self.types(), return_ty).unwrap_or((width, false));
        let final_val = if ret_signed {
            let signed_val = self.pattern_as_signed(unsigned_result, width);
            self.bind(signed_val)
        } else {
            unsigned_result
        };
        self.store_place(destination, final_val, RangeCheck::Required)
    }
}

#[cfg(test)]
#[path = "word_bit_test.rs"]
mod tests;
