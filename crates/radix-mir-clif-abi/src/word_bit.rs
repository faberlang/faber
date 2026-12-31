//! Host and shared CLIF instruction selection for `MirIntrinsic::WordBit(WordBitOp)`.
//!
//! All seven operations act over the receiver's logical `W`-bit pattern (`1 <= W <= 64`)
//! rather than its physical 64-bit storage width:
//! - `.clz()`, `.ctz()`, `.ones()` return an unsigned count in `0..=W` (zero yields `W`, `W`, `0`).
//! - `.rotl(k)`, `.rotr(k)` trap on runtime negative signed `k`, reduce `k mod W` using logical
//!   `W`, and return the receiver's representation (sign-extended for signed integers without
//!   checked-overflow traps).
//! - `.bswap()` reverses `W / 8` bytes for any byte-multiple width `8..=64`.
//! - `.reverse()` reverses exactly `W` bits via portable SWAR bit-reversal + `bswap`.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};
use cranelift_frontend::FunctionBuilder;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeId, TypeTable, WordBitOp};

/// Logical shape of a concrete single-word bit receiver (`1 <= width <= 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordBitReceiver {
    pub width: u16,
    pub signed: bool,
    pub bits_width: Option<BitsWidth>,
}

/// Extract the logical width, signedness, and raw-bits marker of an admitted word-bit type.
pub fn word_bit_receiver_shape(types: &TypeTable, mut ty: TypeId) -> Option<WordBitReceiver> {
    loop {
        let (_, peeled) = types.peel_access_marker(ty);
        match *types.get(peeled) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = inner,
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
                return Some(WordBitReceiver {
                    width: bits,
                    signed,
                    bits_width: None,
                });
            }
            Type::Bits(width) => {
                let bits = width.bits_u16();
                if !(1..=64).contains(&bits) {
                    return None;
                }
                return Some(WordBitReceiver {
                    width: bits,
                    signed: false,
                    bits_width: Some(width),
                });
            }
            _ => return None,
        }
    }
}

/// Return whether a rotate-count semantic type is signed and therefore requires a runtime
/// negative-count trap before modulo reduction.
pub fn rotate_count_is_signed(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        let (_, peeled) = types.peel_access_marker(ty);
        match *types.get(peeled) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = inner,
            Type::Primitive(Primitive::Unsigned) => return false,
            Type::Primitive(Primitive::Int | Primitive::Signed) => return true,
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. } => {
                return matches!(
                    width,
                    NumericWidth::I8
                        | NumericWidth::I16
                        | NumericWidth::I32
                        | NumericWidth::I64
                        | NumericWidth::SignedBits(_)
                );
            }
            _ => return true,
        }
    }
}

/// Low-`width` bit mask as `i64` (`u64::MAX` for `width == 64`, avoiding `1 << 64`).
fn low_mask_i64(width: u16) -> i64 {
    if width >= 64 {
        -1i64
    } else {
        ((1u64 << width) - 1) as i64
    }
}

/// Emit portable 64-bit bit reversal (reverse bits within each byte via 3 SWAR steps, then `bswap`).
fn emit_bitrev64(builder: &mut FunctionBuilder<'_>, v: Value) -> Value {
    let m1 = builder
        .ins()
        .iconst(types::I64, 0x5555_5555_5555_5555u64 as i64);
    let m2 = builder
        .ins()
        .iconst(types::I64, 0x3333_3333_3333_3333u64 as i64);
    let m4 = builder
        .ins()
        .iconst(types::I64, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64);

    let v1_hi = builder.ins().ushr_imm_u(v, 1);
    let v1_hi = builder.ins().band(v1_hi, m1);
    let v1_lo = builder.ins().band(v, m1);
    let v1_lo = builder.ins().ishl_imm_u(v1_lo, 1);
    let v1 = builder.ins().bor(v1_hi, v1_lo);

    let v2_hi = builder.ins().ushr_imm_u(v1, 2);
    let v2_hi = builder.ins().band(v2_hi, m2);
    let v2_lo = builder.ins().band(v1, m2);
    let v2_lo = builder.ins().ishl_imm_u(v2_lo, 2);
    let v2 = builder.ins().bor(v2_hi, v2_lo);

    let v4_hi = builder.ins().ushr_imm_u(v2, 4);
    let v4_hi = builder.ins().band(v4_hi, m4);
    let v4_lo = builder.ins().band(v2, m4);
    let v4_lo = builder.ins().ishl_imm_u(v4_lo, 4);
    let v4 = builder.ins().bor(v4_hi, v4_lo);

    builder.ins().bswap(v4)
}

/// Emit CLIF IR for `op` over an `I64` receiver value with logical `shape`.
///
/// Caller is responsible for any runtime negative-count fault check on `rot_amount` before calling
/// this function. Returns an `I64` carrying the properly normalized (unsigned or sign-extended)
/// result value.
pub fn emit_word_bit_ir(
    builder: &mut FunctionBuilder<'_>,
    op: WordBitOp,
    shape: WordBitReceiver,
    raw_value: Value,
    rot_amount: Option<Value>,
) -> Value {
    let width = shape.width;
    let x = if width < 64 {
        let mask = builder.ins().iconst(types::I64, low_mask_i64(width));
        builder.ins().band(raw_value, mask)
    } else {
        raw_value
    };

    let unsigned_result = match op {
        WordBitOp::Clz => {
            let lz64 = builder.ins().clz(x);
            if width == 64 {
                lz64
            } else {
                let pad = builder.ins().iconst(types::I64, i64::from(64 - width));
                builder.ins().isub(lz64, pad)
            }
        }
        WordBitOp::Ctz => {
            let tz64 = builder.ins().ctz(x);
            if width == 64 {
                tz64
            } else {
                let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, x, 0);
                let w_val = builder.ins().iconst(types::I64, i64::from(width));
                builder.ins().select(is_zero, w_val, tz64)
            }
        }
        WordBitOp::Ones => builder.ins().popcnt(x),
        WordBitOp::Rotl | WordBitOp::Rotr => {
            let k = rot_amount.unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
            if width == 1 {
                x
            } else {
                let r = if width.is_power_of_two() {
                    let mod_mask = builder.ins().iconst(types::I64, i64::from(width - 1));
                    builder.ins().band(k, mod_mask)
                } else {
                    let w_val = builder.ins().iconst(types::I64, i64::from(width));
                    builder.ins().urem(k, w_val)
                };
                if width == 64 {
                    if op == WordBitOp::Rotl {
                        builder.ins().rotl(x, r)
                    } else {
                        builder.ins().rotr(x, r)
                    }
                } else {
                    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, r, 0);
                    let w_val = builder.ins().iconst(types::I64, i64::from(width));
                    let inv_r = builder.ins().isub(w_val, r);
                    let combined = if op == WordBitOp::Rotl {
                        let lo = builder.ins().ishl(x, r);
                        let hi = builder.ins().ushr(x, inv_r);
                        builder.ins().bor(lo, hi)
                    } else {
                        let lo = builder.ins().ushr(x, r);
                        let hi = builder.ins().ishl(x, inv_r);
                        builder.ins().bor(lo, hi)
                    };
                    let mask = builder.ins().iconst(types::I64, low_mask_i64(width));
                    let masked = builder.ins().band(combined, mask);
                    builder.ins().select(is_zero, x, masked)
                }
            }
        }
        WordBitOp::Bswap => {
            let swapped64 = builder.ins().bswap(x);
            if width == 64 {
                swapped64
            } else {
                builder.ins().ushr_imm_u(swapped64, i64::from(64 - width))
            }
        }
        WordBitOp::Reverse => {
            let rev64 = emit_bitrev64(builder, x);
            if width == 64 {
                rev64
            } else {
                builder.ins().ushr_imm_u(rev64, i64::from(64 - width))
            }
        }
    };

    let preserves_signed = matches!(
        op,
        WordBitOp::Rotl | WordBitOp::Rotr | WordBitOp::Bswap | WordBitOp::Reverse
    ) && shape.signed;
    if preserves_signed && width < 64 {
        let shift = i64::from(64 - width);
        let raised = builder.ins().ishl_imm_u(unsigned_result, shift);
        builder.ins().sshr_imm_u(raised, shift)
    } else {
        unsigned_result
    }
}
