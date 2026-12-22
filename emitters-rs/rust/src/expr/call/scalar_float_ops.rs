//! Scalar IEEE 754 `fma` and `ldexp` lowering for Rust codegen.
//!
//! `fma` lowers to Rust's native IEEE 754 `mul_add` at the receiver's own width
//! (`f64::mul_add` or `f32::mul_add`), never widened and double-rounded.
//!
//! `ldexp` lowers to single-rounded pure-Rust IEEE 754 scaling (musl `scalbn`
//! for `f64`, exact `f64` widening followed by a single `as f32` round for
//! `f32`), with zero external crate dependencies and saturating `i128` exponent
//! clamping so extreme signed/unsigned exponents never wrap.

use super::intrinsics::write_float_method_receiver;
use super::{CodegenError, ExprEmitter, HirCallArg, HirExpression, Primitive, Type, TypeId};
use radix_diagnostics::DiagnosticArg;
use radix_types::NumericWidth;

fn scalar_float_width(receiver_ty: &Type) -> Option<NumericWidth> {
    match receiver_ty {
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. }
        | Type::SizedNumeric(Primitive::Float, width) => Some(*width),
        _ => None,
    }
}

/// `a.fma(b, c)` as Rust's IEEE 754 fused `mul_add` at the receiver's own width
/// (`f64::mul_add` or `f32::mul_add`, never widened through `f64` and double-rounded).
pub(super) fn generate_scalar_fma(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    target_ty: TypeId,
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    let [b, c] = args else {
        return Err(CodegenError {
            message: "Rust `fma` takes two arguments".to_owned(),
            args: Vec::new(),
        });
    };
    match scalar_float_width(receiver_ty) {
        Some(NumericWidth::F64 | NumericWidth::F32) => {
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(".mul_add(");
            emitter.expr_as_type(&b.expr, target_ty)?;
            emitter.writer.write(", ");
            emitter.expr_as_type(&c.expr, target_ty)?;
            emitter.writer.write(")");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "Rust scalar `fma` is not supported for this float width",
                vec![DiagnosticArg::new(
                    "issue",
                    "rust_scalar_fma_width_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

/// Whether the `.ldexp(k)` exponent carrier is unsigned (requiring `u128`
/// clamping so values above `i128::MAX`, such as `u128::MAX`, do not wrap
/// negative at `as i128` before clamping).
fn ldexp_exponent_unsigned(
    types: &radix_types::TypeTable,
    ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let Some(mut ty) = ty else {
        return Err(CodegenError::not_yet(
            "Rust scalar `ldexp` exponent type is unknown",
            vec![DiagnosticArg::new(
                "issue",
                "rust_scalar_ldexp_exponent_unsupported",
            )],
        ));
    };
    ty = types.peel_access_marker(ty).1;
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int) => return Ok(false),
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. } => match width {
                NumericWidth::I8 | NumericWidth::I16 | NumericWidth::I32 | NumericWidth::I64 => {
                    return Ok(false);
                }
                NumericWidth::SignedBits(bits) if *bits <= 128 => return Ok(false),
                NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64 => {
                    return Ok(true);
                }
                NumericWidth::UnsignedBits(bits) if *bits <= 128 => return Ok(true),
                _ => {
                    return Err(CodegenError::not_yet(
                        "Rust scalar `ldexp` exponent width is not supported",
                        vec![DiagnosticArg::new(
                            "issue",
                            "rust_scalar_ldexp_exponent_unsupported",
                        )],
                    ));
                }
            },
            _ => {
                return Err(CodegenError::not_yet(
                    "Rust scalar `ldexp` exponent type is not supported",
                    vec![DiagnosticArg::new(
                        "issue",
                        "rust_scalar_ldexp_exponent_unsupported",
                    )],
                ));
            }
        }
    }
}

/// `x.ldexp(k)` as exact single-rounded IEEE 754 `x * 2^k` in pure Rust std.
///
/// WHY: `f64::ldexp` is not in Rust stable `std`, and rewriting to `x * exp2(k)`
/// double-rounds and overflows/underflows intermediate powers of two. For `f64`,
/// two steps of `2^1023` (positive) or `2^-969` (negative, keeping every
/// normal-to-subnormal boundary above `2^-1022` until the final multiply) yield
/// single-rounded IEEE 754 results for all finite, subnormal, zero, infinite,
/// and NaN inputs. For `f32`, widening to `f64` and scaling by clamped `[-500, 500]`
/// stays strictly within normal `f64` exponents so the multiply is bit-exact and
/// `as f32` performs the sole IEEE 754 rounding.
pub(super) fn generate_scalar_ldexp(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    let [k] = args else {
        return Err(CodegenError {
            message: "Rust `ldexp` takes one argument".to_owned(),
            args: Vec::new(),
        });
    };
    let is_f64 = match scalar_float_width(receiver_ty) {
        Some(NumericWidth::F64) => true,
        Some(NumericWidth::F32) => false,
        _ => {
            return Err(CodegenError::not_yet(
                "Rust scalar `ldexp` is not supported for this float width",
                vec![DiagnosticArg::new(
                    "issue",
                    "rust_scalar_ldexp_width_unsupported",
                )],
            ));
        }
    };
    let unsigned_exp = ldexp_exponent_unsigned(emitter.types, k.expr.ty)?;
    let x = emitter.codegen.temp_name('x', receiver.id.0);
    let n = emitter.codegen.temp_name('n', k.expr.id.0);
    if is_f64 {
        let clamp_suffix = if unsigned_exp {
            ") as u128).min(10000) as i32; "
        } else {
            ") as i128).clamp(-10000, 10000) as i32; "
        };
        emitter.writer.write(&format!("{{ let mut {x}: f64 = "));
        write_float_method_receiver(emitter, receiver, receiver_ty)?;
        emitter.writer.write(&format!("; let mut {n}: i32 = (("));
        emitter.generate_narrowed_use(&k.expr)?;
        emitter.writer.write(&format!(
            "{clamp_suffix}\
             if {n} > 1023 {{ {x} *= f64::from_bits(0x7fe0_0000_0000_0000); {n} -= 1023; \
             if {n} > 1023 {{ {x} *= f64::from_bits(0x7fe0_0000_0000_0000); {n} -= 1023; \
             if {n} > 1023 {{ {n} = 1023; }} }} }} \
             else if {n} < -1022 {{ {x} *= f64::from_bits(0x0360_0000_0000_0000); {n} += 969; \
             if {n} < -1022 {{ {x} *= f64::from_bits(0x0360_0000_0000_0000); {n} += 969; \
             if {n} < -1022 {{ {n} = -1022; }} }} }} \
             {x} * f64::from_bits((({n} + 1023) as u64) << 52) }}"
        ));
    } else {
        let clamp_suffix = if unsigned_exp {
            ") as u128).min(500) as i32; "
        } else {
            ") as i128).clamp(-500, 500) as i32; "
        };
        emitter.writer.write(&format!("{{ let {x}: f32 = "));
        write_float_method_receiver(emitter, receiver, receiver_ty)?;
        emitter.writer.write(&format!("; let {n}: i32 = (("));
        emitter.generate_narrowed_use(&k.expr)?;
        emitter.writer.write(&format!(
            "{clamp_suffix}\
             (({x} as f64) * f64::from_bits((({n} + 1023) as u64) << 52)) as f32 }}"
        ));
    }
    Ok(())
}
