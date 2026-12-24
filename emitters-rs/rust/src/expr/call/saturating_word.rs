//! Rust emission for numeric methods on `saturating<W>` cells.
//!
//! The checker reads a saturating cell as an exact integer and selects the
//! carrier the method math runs in (`i64`, or `u64` for `saturating<u64>`); the
//! destination store applies saturation.

use super::{CodegenError, ExprEmitter, HirCallArg, HirExpression, TypeId};
use crate::intrinsics::{self, MethodIntrinsic, MirCollectionOp};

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
) -> Result<bool, CodegenError> {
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
