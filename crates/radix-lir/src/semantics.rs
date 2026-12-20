//! Pure Rust reference semantics for LIR scalar operations.
//!
//! `radix-lir-oracle` executes these functions directly, and native backends are tested
//! against them. Keeping the numeric laws in one module guarantees that flooring division,
//! overflow detection, saturating arithmetic, and named rounding modes cannot drift
//! between the oracle and the code generators.

use crate::ir::{BitOp, CmpOp, ConvertOp, FloatBinOp, IntBinOp, IntOvfOp, IntSatOp};
use crate::types::{LaneTy, RoundingMode, TrapKind, Ty};

/// Bit-exact scalar or 128-bit vector runtime value used by [`eval_int_bin`] and `radix-lir-oracle`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    F32(f32),
    F64(f64),
    Ptr(u64),
    V128(LaneTy, [u8; 16]),
}

impl Scalar {
    /// Machine type of this scalar value.
    pub const fn ty(self) -> Ty {
        match self {
            Self::I8(_) => Ty::I8,
            Self::I16(_) => Ty::I16,
            Self::I32(_) => Ty::I32,
            Self::I64(_) => Ty::I64,
            Self::I128(_) => Ty::I128,
            Self::F32(_) => Ty::F32,
            Self::F64(_) => Ty::F64,
            Self::Ptr(_) => Ty::Ptr,
            Self::V128(lane, _) => Ty::V128(lane),
        }
    }

    /// Encode this scalar as little-endian bytes for a consumer with `ptr_bytes`.
    /// [`Ty::Ptr`] is `ptr_bytes` bytes (4 narrows to the low 32 bits); canonical is 8.
    pub fn to_le_bytes(self, ptr_bytes: u32) -> Vec<u8> {
        match self {
            Self::I8(v) => v.to_le_bytes().to_vec(),
            Self::I16(v) => v.to_le_bytes().to_vec(),
            Self::I32(v) => v.to_le_bytes().to_vec(),
            Self::I64(v) => v.to_le_bytes().to_vec(),
            Self::I128(v) => v.to_le_bytes().to_vec(),
            Self::F32(v) => v.to_le_bytes().to_vec(),
            Self::F64(v) => v.to_le_bytes().to_vec(),
            Self::Ptr(v) => {
                if ptr_bytes == 4 {
                    #[allow(clippy::cast_possible_truncation)]
                    let narrow = v as u32;
                    narrow.to_le_bytes().to_vec()
                } else {
                    v.to_le_bytes().to_vec()
                }
            }
            Self::V128(_, bytes) => bytes.to_vec(),
        }
    }

    /// Decode a scalar of `ty` from little-endian bytes.
    pub fn from_le_bytes(ty: Ty, bytes: &[u8]) -> Option<Self> {
        match ty {
            Ty::I8 => Some(Self::I8(i8::from_le_bytes(bytes.try_into().ok()?))),
            Ty::I16 => Some(Self::I16(i16::from_le_bytes(bytes.try_into().ok()?))),
            Ty::I32 => Some(Self::I32(i32::from_le_bytes(bytes.try_into().ok()?))),
            Ty::I64 => Some(Self::I64(i64::from_le_bytes(bytes.try_into().ok()?))),
            Ty::I128 => Some(Self::I128(i128::from_le_bytes(bytes.try_into().ok()?))),
            Ty::F32 => Some(Self::F32(f32::from_le_bytes(bytes.try_into().ok()?))),
            Ty::F64 => Some(Self::F64(f64::from_le_bytes(bytes.try_into().ok()?))),
            Ty::Ptr => match bytes.len() {
                4 => Some(Self::Ptr(u64::from(u32::from_le_bytes(
                    bytes.try_into().ok()?,
                )))),
                8 => Some(Self::Ptr(u64::from_le_bytes(bytes.try_into().ok()?))),
                _ => None,
            },
            Ty::V128(lane) => Some(Self::V128(lane, bytes.try_into().ok()?)),
        }
    }
}

/// Reference evaluation failure (either a Faber trap or an invalid operand type).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalError {
    Trap(TrapKind),
    TypeMismatch,
}

fn sdiv_floor_i128(a: i128, b: i128) -> Result<i128, EvalError> {
    if b == 0 {
        return Err(EvalError::Trap(TrapKind::DivisionByZero));
    }
    if a == i128::MIN && b == -1 {
        return Err(EvalError::Trap(TrapKind::StoreOverflow));
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        Ok(q - 1)
    } else {
        Ok(q)
    }
}

fn srem_floor_i128(a: i128, b: i128) -> Result<i128, EvalError> {
    if b == 0 {
        return Err(EvalError::Trap(TrapKind::DivisionByZero));
    }
    if a == i128::MIN && b == -1 {
        return Ok(0);
    }
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        Ok(r + b)
    } else {
        Ok(r)
    }
}

macro_rules! eval_int_bin_width {
    ($signed:ty, $unsigned:ty, $ctor:ident, $op:expr, $a:expr, $b:expr) => {{
        let ua = $a.cast_unsigned();
        let ub = $b.cast_unsigned();
        let out: $signed = match $op {
            IntBinOp::Add => $a.wrapping_add($b),
            IntBinOp::Sub => $a.wrapping_sub($b),
            IntBinOp::Mul => $a.wrapping_mul($b),
            IntBinOp::SDivFloor => {
                if $a == <$signed>::MIN && $b == -1 {
                    return Err(EvalError::Trap(TrapKind::StoreOverflow));
                }
                let q = sdiv_floor_i128(i128::from($a), i128::from($b))?;
                #[allow(clippy::cast_possible_truncation)]
                {
                    q as $signed
                }
            }
            IntBinOp::SRemFloor => {
                let r = srem_floor_i128(i128::from($a), i128::from($b))?;
                #[allow(clippy::cast_possible_truncation)]
                {
                    r as $signed
                }
            }
            IntBinOp::UDiv => {
                if ub == 0 {
                    return Err(EvalError::Trap(TrapKind::DivisionByZero));
                }
                (ua / ub).cast_signed()
            }
            IntBinOp::URem => {
                if ub == 0 {
                    return Err(EvalError::Trap(TrapKind::DivisionByZero));
                }
                (ua % ub).cast_signed()
            }
        };
        Ok(Scalar::$ctor(out))
    }};
}

/// Evaluate [`IntBinOp`] with Faber's mathematical flooring `/` and `%`.
///
/// # Errors
/// Returns [`EvalError::Trap`] on division/remainder by zero or signed `MIN / -1`,
/// and [`EvalError::TypeMismatch`] if operand types disagree or are non-integer.
pub fn eval_int_bin(op: IntBinOp, lhs: Scalar, rhs: Scalar) -> Result<Scalar, EvalError> {
    match (lhs, rhs) {
        (Scalar::I8(a), Scalar::I8(b)) => eval_int_bin_width!(i8, u8, I8, op, a, b),
        (Scalar::I16(a), Scalar::I16(b)) => eval_int_bin_width!(i16, u16, I16, op, a, b),
        (Scalar::I32(a), Scalar::I32(b)) => eval_int_bin_width!(i32, u32, I32, op, a, b),
        (Scalar::I64(a), Scalar::I64(b)) => eval_int_bin_width!(i64, u64, I64, op, a, b),
        (Scalar::I128(a), Scalar::I128(b)) => eval_int_bin_width!(i128, u128, I128, op, a, b),
        _ => Err(EvalError::TypeMismatch),
    }
}

macro_rules! eval_int_ovf_width {
    ($ctor:ident, $op:expr, $a:expr, $b:expr) => {{
        let (val, ovf) = match $op {
            IntOvfOp::SAddOvf => $a.overflowing_add($b),
            IntOvfOp::SSubOvf => $a.overflowing_sub($b),
            IntOvfOp::SMulOvf => $a.overflowing_mul($b),
            IntOvfOp::UAddOvf => {
                let (u, o) = $a.cast_unsigned().overflowing_add($b.cast_unsigned());
                (u.cast_signed(), o)
            }
            IntOvfOp::USubOvf => {
                let (u, o) = $a.cast_unsigned().overflowing_sub($b.cast_unsigned());
                (u.cast_signed(), o)
            }
            IntOvfOp::UMulOvf => {
                let (u, o) = $a.cast_unsigned().overflowing_mul($b.cast_unsigned());
                (u.cast_signed(), o)
            }
        };
        Ok((Scalar::$ctor(val), Scalar::I8(i8::from(ovf))))
    }};
}

/// Evaluate [`IntOvfOp`], returning `(wrapped_result, overflow_flag_i8)`.
///
/// # Errors
/// Returns [`EvalError::TypeMismatch`] if operand types disagree or are non-integer.
pub fn eval_int_ovf(op: IntOvfOp, lhs: Scalar, rhs: Scalar) -> Result<(Scalar, Scalar), EvalError> {
    match (lhs, rhs) {
        (Scalar::I8(a), Scalar::I8(b)) => eval_int_ovf_width!(I8, op, a, b),
        (Scalar::I16(a), Scalar::I16(b)) => eval_int_ovf_width!(I16, op, a, b),
        (Scalar::I32(a), Scalar::I32(b)) => eval_int_ovf_width!(I32, op, a, b),
        (Scalar::I64(a), Scalar::I64(b)) => eval_int_ovf_width!(I64, op, a, b),
        (Scalar::I128(a), Scalar::I128(b)) => eval_int_ovf_width!(I128, op, a, b),
        _ => Err(EvalError::TypeMismatch),
    }
}

macro_rules! eval_int_sat_width {
    ($ctor:ident, $op:expr, $a:expr, $b:expr) => {{
        let out = match $op {
            IntSatOp::SAddSat => $a.saturating_add($b),
            IntSatOp::SSubSat => $a.saturating_sub($b),
            IntSatOp::UAddSat => $a
                .cast_unsigned()
                .saturating_add($b.cast_unsigned())
                .cast_signed(),
            IntSatOp::USubSat => $a
                .cast_unsigned()
                .saturating_sub($b.cast_unsigned())
                .cast_signed(),
        };
        Ok(Scalar::$ctor(out))
    }};
}

/// Evaluate [`IntSatOp`].
///
/// # Errors
/// Returns [`EvalError::TypeMismatch`] if operand types disagree or are non-integer.
pub fn eval_int_sat(op: IntSatOp, lhs: Scalar, rhs: Scalar) -> Result<Scalar, EvalError> {
    match (lhs, rhs) {
        (Scalar::I8(a), Scalar::I8(b)) => eval_int_sat_width!(I8, op, a, b),
        (Scalar::I16(a), Scalar::I16(b)) => eval_int_sat_width!(I16, op, a, b),
        (Scalar::I32(a), Scalar::I32(b)) => eval_int_sat_width!(I32, op, a, b),
        (Scalar::I64(a), Scalar::I64(b)) => eval_int_sat_width!(I64, op, a, b),
        (Scalar::I128(a), Scalar::I128(b)) => eval_int_sat_width!(I128, op, a, b),
        _ => Err(EvalError::TypeMismatch),
    }
}

/// Evaluate [`FloatBinOp`] under IEEE-754 semantics.
///
/// # Errors
/// Returns [`EvalError::TypeMismatch`] if operand types disagree or are non-float.
pub fn eval_float_bin(op: FloatBinOp, lhs: Scalar, rhs: Scalar) -> Result<Scalar, EvalError> {
    match (lhs, rhs) {
        (Scalar::F32(a), Scalar::F32(b)) => Ok(Scalar::F32(match op {
            FloatBinOp::Add => a + b,
            FloatBinOp::Sub => a - b,
            FloatBinOp::Mul => a * b,
            FloatBinOp::Div => a / b,
        })),
        (Scalar::F64(a), Scalar::F64(b)) => Ok(Scalar::F64(match op {
            FloatBinOp::Add => a + b,
            FloatBinOp::Sub => a - b,
            FloatBinOp::Mul => a * b,
            FloatBinOp::Div => a / b,
        })),
        _ => Err(EvalError::TypeMismatch),
    }
}

macro_rules! eval_bit_width {
    ($ctor:ident, $op:expr, $a:expr, $b:expr) => {{
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let shift = $b as u32;
        let out = match $op {
            BitOp::And => $a & $b,
            BitOp::Or => $a | $b,
            BitOp::Xor => $a ^ $b,
            BitOp::Shl => $a.wrapping_shl(shift),
            BitOp::LShr => $a.cast_unsigned().wrapping_shr(shift).cast_signed(),
            BitOp::AShr => $a.wrapping_shr(shift),
        };
        Ok(Scalar::$ctor(out))
    }};
}

/// Evaluate [`BitOp`] on integer bit carriers.
///
/// # Errors
/// Returns [`EvalError::TypeMismatch`] if operand types disagree or are non-integer.
pub fn eval_bit(op: BitOp, lhs: Scalar, rhs: Scalar) -> Result<Scalar, EvalError> {
    match (lhs, rhs) {
        (Scalar::I8(a), Scalar::I8(b)) => eval_bit_width!(I8, op, a, b),
        (Scalar::I16(a), Scalar::I16(b)) => eval_bit_width!(I16, op, a, b),
        (Scalar::I32(a), Scalar::I32(b)) => eval_bit_width!(I32, op, a, b),
        (Scalar::I64(a), Scalar::I64(b)) => eval_bit_width!(I64, op, a, b),
        (Scalar::I128(a), Scalar::I128(b)) => eval_bit_width!(I128, op, a, b),
        _ => Err(EvalError::TypeMismatch),
    }
}

/// Evaluate [`CmpOp`], returning `Scalar::I8(0 | 1)`.
///
/// # Errors
/// Returns [`EvalError::TypeMismatch`] if operand types disagree or do not match the predicate.
pub fn eval_cmp(op: CmpOp, lhs: Scalar, rhs: Scalar) -> Result<Scalar, EvalError> {
    let flag = match (lhs, rhs) {
        (Scalar::I8(a), Scalar::I8(b)) => cmp_int(
            op,
            i128::from(a),
            i128::from(b),
            u128::from(a.cast_unsigned()),
            u128::from(b.cast_unsigned()),
        )?,
        (Scalar::I16(a), Scalar::I16(b)) => cmp_int(
            op,
            i128::from(a),
            i128::from(b),
            u128::from(a.cast_unsigned()),
            u128::from(b.cast_unsigned()),
        )?,
        (Scalar::I32(a), Scalar::I32(b)) => cmp_int(
            op,
            i128::from(a),
            i128::from(b),
            u128::from(a.cast_unsigned()),
            u128::from(b.cast_unsigned()),
        )?,
        (Scalar::I64(a), Scalar::I64(b)) => cmp_int(
            op,
            i128::from(a),
            i128::from(b),
            u128::from(a.cast_unsigned()),
            u128::from(b.cast_unsigned()),
        )?,
        (Scalar::I128(a), Scalar::I128(b)) => {
            cmp_int(op, a, b, a.cast_unsigned(), b.cast_unsigned())?
        }
        (Scalar::Ptr(a), Scalar::Ptr(b)) => cmp_int(
            op,
            i128::from(a),
            i128::from(b),
            u128::from(a),
            u128::from(b),
        )?,
        (Scalar::F32(a), Scalar::F32(b)) => cmp_float(op, f64::from(a), f64::from(b))?,
        (Scalar::F64(a), Scalar::F64(b)) => cmp_float(op, a, b)?,
        _ => return Err(EvalError::TypeMismatch),
    };
    Ok(Scalar::I8(i8::from(flag)))
}

fn cmp_int(op: CmpOp, sa: i128, sb: i128, ua: u128, ub: u128) -> Result<bool, EvalError> {
    match op {
        CmpOp::Eq => Ok(sa == sb),
        CmpOp::Ne => Ok(sa != sb),
        CmpOp::SLt => Ok(sa < sb),
        CmpOp::SLe => Ok(sa <= sb),
        CmpOp::SGt => Ok(sa > sb),
        CmpOp::SGe => Ok(sa >= sb),
        CmpOp::ULt => Ok(ua < ub),
        CmpOp::ULe => Ok(ua <= ub),
        CmpOp::UGt => Ok(ua > ub),
        CmpOp::UGe => Ok(ua >= ub),
        _ => Err(EvalError::TypeMismatch),
    }
}

#[allow(clippy::float_cmp)]
fn cmp_float(op: CmpOp, a: f64, b: f64) -> Result<bool, EvalError> {
    match op {
        CmpOp::FEq => Ok(a == b),
        CmpOp::FNe => Ok(a != b),
        CmpOp::FLt => Ok(a < b),
        CmpOp::FLe => Ok(a <= b),
        CmpOp::FGt => Ok(a > b),
        CmpOp::FGe => Ok(a >= b),
        _ => Err(EvalError::TypeMismatch),
    }
}

fn round_f64(value: f64, mode: RoundingMode) -> f64 {
    match mode {
        RoundingMode::HalfEven => value.round_ties_even(),
        RoundingMode::Floor => value.floor(),
        RoundingMode::Ceil => value.ceil(),
        RoundingMode::Trunc => value.trunc(),
    }
}

fn as_signed_i128(s: Scalar) -> Option<i128> {
    match s {
        Scalar::I8(v) => Some(i128::from(v)),
        Scalar::I16(v) => Some(i128::from(v)),
        Scalar::I32(v) => Some(i128::from(v)),
        Scalar::I64(v) => Some(i128::from(v)),
        Scalar::I128(v) => Some(v),
        _ => None,
    }
}

fn as_unsigned_u128(s: Scalar) -> Option<u128> {
    match s {
        Scalar::I8(v) => Some(u128::from(v.cast_unsigned())),
        Scalar::I16(v) => Some(u128::from(v.cast_unsigned())),
        Scalar::I32(v) => Some(u128::from(v.cast_unsigned())),
        Scalar::I64(v) => Some(u128::from(v.cast_unsigned())),
        Scalar::I128(v) => Some(v.cast_unsigned()),
        _ => None,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn from_i128_trunc(v: i128, dst: Ty) -> Result<Scalar, EvalError> {
    match dst {
        Ty::I8 => Ok(Scalar::I8(v as i8)),
        Ty::I16 => Ok(Scalar::I16(v as i16)),
        Ty::I32 => Ok(Scalar::I32(v as i32)),
        Ty::I64 => Ok(Scalar::I64(v as i64)),
        Ty::I128 => Ok(Scalar::I128(v)),
        _ => Err(EvalError::TypeMismatch),
    }
}

/// Evaluate [`ConvertOp`] from `src` to `dst` for a consumer with `ptr_bytes`.
/// Pointer bitcasts are the canonical `Ptr <-> I64` form; with `ptr_bytes == 4` a
/// consumer narrows: `Ptr -> I64` zero-extends the low 32 bits, `I64 -> Ptr` keeps them.
/// `Ptr <-> I32` is never a Lir form.
///
/// # Errors
/// Returns [`EvalError::Trap`] when a float-to-int conversion receives NaN, infinity,
/// or an out-of-range value, and [`EvalError::TypeMismatch`] for illegal type pairs.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn eval_convert(
    op: ConvertOp,
    src: Scalar,
    dst: Ty,
    ptr_bytes: u32,
) -> Result<Scalar, EvalError> {
    match op {
        ConvertOp::SExt | ConvertOp::Trunc => {
            let v = as_signed_i128(src).ok_or(EvalError::TypeMismatch)?;
            from_i128_trunc(v, dst)
        }
        ConvertOp::ZExt => {
            let v = as_unsigned_u128(src).ok_or(EvalError::TypeMismatch)?;
            from_i128_trunc(v.cast_signed(), dst)
        }
        ConvertOp::SIntToFloat => {
            let v = as_signed_i128(src).ok_or(EvalError::TypeMismatch)?;
            match dst {
                Ty::F32 => Ok(Scalar::F32(v as f32)),
                Ty::F64 => Ok(Scalar::F64(v as f64)),
                _ => Err(EvalError::TypeMismatch),
            }
        }
        ConvertOp::UIntToFloat => {
            let v = as_unsigned_u128(src).ok_or(EvalError::TypeMismatch)?;
            match dst {
                Ty::F32 => Ok(Scalar::F32(v as f32)),
                Ty::F64 => Ok(Scalar::F64(v as f64)),
                _ => Err(EvalError::TypeMismatch),
            }
        }
        ConvertOp::FloatToSInt(mode) => {
            let f = match src {
                Scalar::F32(v) => f64::from(v),
                Scalar::F64(v) => v,
                _ => return Err(EvalError::TypeMismatch),
            };
            if !f.is_finite() {
                return Err(EvalError::Trap(TrapKind::ConversionFailed));
            }
            let r = round_f64(f, mode);
            match dst {
                Ty::I8 if (f64::from(i8::MIN)..=f64::from(i8::MAX)).contains(&r) => {
                    Ok(Scalar::I8(r as i8))
                }
                Ty::I16 if (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&r) => {
                    Ok(Scalar::I16(r as i16))
                }
                Ty::I32 if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&r) => {
                    Ok(Scalar::I32(r as i32))
                }
                Ty::I64 if (i64::MIN as f64..9_223_372_036_854_775_808.0).contains(&r) => {
                    Ok(Scalar::I64(r as i64))
                }
                Ty::I128
                    if (-170_141_183_460_469_231_731_687_303_715_884_105_728.0
                        ..170_141_183_460_469_231_731_687_303_715_884_105_728.0)
                        .contains(&r) =>
                {
                    Ok(Scalar::I128(r as i128))
                }
                Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::I128 => {
                    Err(EvalError::Trap(TrapKind::ConversionFailed))
                }
                _ => Err(EvalError::TypeMismatch),
            }
        }
        ConvertOp::FloatToUInt(mode) => {
            let f = match src {
                Scalar::F32(v) => f64::from(v),
                Scalar::F64(v) => v,
                _ => return Err(EvalError::TypeMismatch),
            };
            if !f.is_finite() {
                return Err(EvalError::Trap(TrapKind::ConversionFailed));
            }
            let r = round_f64(f, mode);
            if r < 0.0 {
                return Err(EvalError::Trap(TrapKind::ConversionFailed));
            }
            match dst {
                Ty::I8 if r <= f64::from(u8::MAX) => Ok(Scalar::I8((r as u8).cast_signed())),
                Ty::I16 if r <= f64::from(u16::MAX) => Ok(Scalar::I16((r as u16).cast_signed())),
                Ty::I32 if r <= f64::from(u32::MAX) => Ok(Scalar::I32((r as u32).cast_signed())),
                Ty::I64 if r < 18_446_744_073_709_551_616.0 => {
                    Ok(Scalar::I64((r as u64).cast_signed()))
                }
                Ty::I128 if r < 340_282_366_920_938_463_463_374_607_431_768_211_456.0 => {
                    Ok(Scalar::I128((r as u128).cast_signed()))
                }
                Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::I128 => {
                    Err(EvalError::Trap(TrapKind::ConversionFailed))
                }
                _ => Err(EvalError::TypeMismatch),
            }
        }
        ConvertOp::FloatPromote => match (src, dst) {
            (Scalar::F32(v), Ty::F64) => Ok(Scalar::F64(f64::from(v))),
            _ => Err(EvalError::TypeMismatch),
        },
        ConvertOp::FloatDemote => match (src, dst) {
            (Scalar::F64(v), Ty::F32) => Ok(Scalar::F32(v as f32)),
            _ => Err(EvalError::TypeMismatch),
        },
        ConvertOp::Bitcast => match (src, dst) {
            (Scalar::F32(v), Ty::I32) => Ok(Scalar::I32(v.to_bits().cast_signed())),
            (Scalar::I32(v), Ty::F32) => Ok(Scalar::F32(f32::from_bits(v.cast_unsigned()))),
            (Scalar::F64(v), Ty::I64) => Ok(Scalar::I64(v.to_bits().cast_signed())),
            (Scalar::I64(v), Ty::F64) => Ok(Scalar::F64(f64::from_bits(v.cast_unsigned()))),
            (Scalar::Ptr(v), Ty::I64) if ptr_bytes == 4 => Ok(Scalar::I64(i64::from(v as u32))),
            (Scalar::I64(v), Ty::Ptr) if ptr_bytes == 4 => {
                Ok(Scalar::Ptr(u64::from(v.cast_unsigned() as u32)))
            }
            (Scalar::Ptr(v), Ty::I64) => Ok(Scalar::I64(v.cast_signed())),
            (Scalar::I64(v), Ty::Ptr) => Ok(Scalar::Ptr(v.cast_unsigned())),
            _ => Err(EvalError::TypeMismatch),
        },
    }
}
