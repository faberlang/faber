//! Rust emission for numeric methods on `saturating<W>` cells.
//!
//! The checker reads a saturating cell as an exact integer and selects the
//! carrier the method math runs in (`i64`, or `u64` for `saturating<u64>`); the
//! destination store applies saturation.

use super::intrinsics::{
    TrimOutcome, exponent_is_unsigned, finish_scalar_arith_outcome_for, trim_outcome,
    write_modular_shift_count,
};
use super::{CodegenError, ExprEmitter, HirCallArg, HirExpression, TypeId};
use crate::intrinsics::{self, IntrinsicId, MethodIntrinsic, MirCollectionOp};
use radix_diagnostics::DiagnosticArg;

/// Emit a numeric method on a saturating integer cell.
///
/// Only the value methods the checker admits are lowered here; other names
/// keep their previous emission path.
pub(super) fn generate_saturating_word_numeric_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    width: radix_types::NumericWidth,
    target_ty: TypeId,
    args: &[HirCallArg],
    is_power_glyph: bool,
) -> Result<bool, CodegenError> {
    if entry.id() == Some(IntrinsicId::Power) {
        generate_saturating_word_power(emitter, receiver, width, &args[0].expr, is_power_glyph)?;
        return Ok(true);
    }
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    let carrier = if width == radix_types::NumericWidth::U64 {
        "u64"
    } else {
        "i64"
    };
    let unsigned = width == radix_types::NumericWidth::U64;
    match op {
        MirCollectionOp::Absolute => {
            write_saturating_word_carrier_receiver(emitter, receiver, carrier)?;
            // Unsigned values are their own magnitude; only the signed carrier
            // has an `abs` method.
            if !unsigned {
                emitter.writer.write(".abs()");
            }
        }
        MirCollectionOp::Signum => {
            if unsigned {
                let value = emitter.codegen.temp_name('s', receiver.id.0);
                emitter.writer.write("{ let ");
                emitter.writer.write(&value);
                emitter.writer.write(" = ");
                write_saturating_word_carrier_receiver(emitter, receiver, carrier)?;
                emitter.writer.write("; if ");
                emitter.writer.write(&value);
                emitter.writer.write(" == 0 { 0u64 } else { 1u64 } }");
            } else {
                write_saturating_word_carrier_receiver(emitter, receiver, carrier)?;
                emitter.writer.write(".signum()");
            }
        }
        MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
            let exact = super::super::exact_int::is_exact_computation(emitter, &args[0].expr);
            if exact {
                super::super::exact_int::write_exact(emitter, receiver, true)?;
            } else {
                write_saturating_word_carrier_receiver(emitter, receiver, carrier)?;
            }
            emitter.writer.write(if op == MirCollectionOp::Minimum {
                ".min("
            } else {
                ".max("
            });
            if exact {
                super::super::exact_int::write_exact(emitter, &args[0].expr, false)?;
            } else {
                write_saturating_word_carrier_arg(emitter, &args[0].expr, target_ty, carrier)?;
            }
            emitter.writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_saturating_word_carrier_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    carrier: &str,
) -> Result<(), CodegenError> {
    emitter.writer.write("((");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(") as ");
    emitter.writer.write(carrier);
    emitter.writer.write(")");
    Ok(())
}

fn write_saturating_word_carrier_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target_ty: TypeId,
    carrier: &str,
) -> Result<(), CodegenError> {
    emitter.writer.write("((");
    emitter.expr_as_type(arg, target_ty)?;
    emitter.writer.write(") as ");
    emitter.writer.write(carrier);
    emitter.writer.write(")");
    Ok(())
}

fn saturating_word_power_carrier(
    width: radix_types::NumericWidth,
) -> Result<&'static str, CodegenError> {
    use radix_types::NumericWidth;
    match width {
        NumericWidth::U64 => Ok("u64"),
        NumericWidth::I8
        | NumericWidth::I16
        | NumericWidth::I32
        | NumericWidth::I64
        | NumericWidth::U8
        | NumericWidth::U16
        | NumericWidth::U32 => Ok("i64"),
        NumericWidth::SignedBits(b) | NumericWidth::UnsignedBits(b) if b <= 64 => Ok("i64"),
        _ => {
            let marker = width.faber_marker().into_owned();
            let issue = if width.is_over_128_int() {
                "wide_int_width_target_unsupported_not_yet"
            } else {
                "saturating_word_power_carrier_unsupported_not_yet"
            };
            Err(CodegenError::not_yet(
                format!(
                    "the saturating integer width `{marker}` has no power lowering on the HirRust target"
                ),
                vec![
                    DiagnosticArg::new("issue", issue),
                    DiagnosticArg::new("type", marker),
                    DiagnosticArg::new("target", "HirRust"),
                ],
            ))
        }
    }
}

fn generate_saturating_word_power(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    width: radix_types::NumericWidth,
    arg: &HirExpression,
    is_power_glyph: bool,
) -> Result<(), CodegenError> {
    let carrier = saturating_word_power_carrier(width)?;
    let outcome = if is_power_glyph {
        TrimOutcome::Trap
    } else {
        trim_outcome(emitter)
    };
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    let base = emitter.codegen.temp_name('b', receiver.id.0);
    let exp = emitter.codegen.temp_name('e', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&base);
    emitter.writer.write(": ");
    emitter.writer.write(carrier);
    emitter.writer.write(" = ");
    write_saturating_word_carrier_receiver(emitter, receiver, carrier)?;
    emitter.writer.write("; ");
    write_modular_shift_count(emitter, &exp, arg)?;
    let exp_unsigned = exponent_is_unsigned(emitter, arg.ty);
    if !exp_unsigned {
        emitter.writer.write("if (");
        emitter.writer.write(&exp);
        emitter
            .writer
            .write(" as i128) < 0 { Err(\"integer power failed: negative exponent\".to_string()) } else { ");
    }
    emitter.writer.write("u32::try_from(");
    emitter.writer.write(&exp);
    emitter.writer.write(").ok().and_then(|e| ");
    emitter.writer.write(&base);
    emitter
        .writer
        .write(".checked_pow(e)).ok_or_else(|| \"integer overflow\".to_string())");
    if !exp_unsigned {
        emitter.writer.write(" }");
    }
    emitter.writer.write(" }");
    finish_scalar_arith_outcome_for(emitter, outcome)?;
    Ok(())
}
