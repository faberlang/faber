//! Scalar float activation lowering (`sigmoid`, `gelu`, `silu`) for Rust codegen.
//!
//! Host `gelu` and `silu` key their work precision on the call's semantic result
//! type so bare `f32` and `trapping<f32>` (whose `SameAsReceiver` result is bare
//! `f32`) widen once to binary64 and round once back to `f32`, while
//! `saturating<f32>` and ranged `f32` cells keep per-step `f32` composition —
//! matching host MIR lowering.

use super::intrinsics::write_float_method_receiver;
use super::{CodegenError, ExprEmitter, HirExpression, Primitive, Type, TypeId};

/// Emit the logistic activation on a scalar float, composing `tanh` the way
/// the MIR lane does: `0.5 * (1 + tanh(x / 2))` is stable for a large negative
/// argument, where `1 / (1 + exp(-x))` would overflow. An `f32` receiver rounds
/// each step back to single precision, as the runner stores it; a float width
/// with no spelling here fails closed.
pub(super) fn generate_scalar_sigmoid(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
) -> Result<(), CodegenError> {
    use radix_types::NumericWidth;
    let width = match receiver_ty {
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. }
        | Type::SizedNumeric(Primitive::Float, width) => Some(*width),
        _ => None,
    };
    match width {
        Some(NumericWidth::F64) => {
            emitter.writer.write("(0.5 * (1.0 + (");
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(" * 0.5).tanh()))");
        }
        Some(NumericWidth::F32) => {
            emitter.writer.write("(0.5f32 * (1.0f32 + (((");
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(" * 0.5f32) as f64).tanh() as f32)))");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "Rust scalar `sigmoid` is not supported for this float width",
                Vec::new(),
            ));
        }
    }
    Ok(())
}

/// Precision policy for a host scalar activation (`gelu` / `silu`), keyed on the
/// call's semantic result type so Rust matches MIR lowering across bare, trapping,
/// saturating, and ranged floats.
#[derive(Clone, Copy)]
enum ScalarActivationMode {
    DirectF64,
    WideF32,
    NarrowF32,
}

fn scalar_activation_mode(
    types: &radix_types::TypeTable,
    mut result_ty: TypeId,
) -> Option<ScalarActivationMode> {
    use radix_types::NumericWidth;
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = types.get(result_ty) {
        result_ty = *inner;
    }
    match types.get(result_ty) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::PolicyFloat(_, NumericWidth::F64)
        | Type::RangedFloat {
            width: NumericWidth::F64,
            ..
        } => Some(ScalarActivationMode::DirectF64),
        // Bare `f32` and `trapping<f32>` (whose `SameAsReceiver` result is bare `f32`)
        // compute in binary64 and round once at the result, matching host MIR.
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
            Some(ScalarActivationMode::WideF32)
        }
        // `saturating<f32>` and ranged `f32` keep their cell type as the result type and
        // compose per-step in `f32`, matching host MIR.
        Type::PolicyFloat(_, NumericWidth::F32)
        | Type::RangedFloat {
            width: NumericWidth::F32,
            ..
        } => Some(ScalarActivationMode::NarrowF32),
        _ => None,
    }
}

/// Emit the tanh-approximation GELU activation on a scalar float, evaluating the
/// receiver once. Matches the MIR lowering formula and host f64 widening contract.
pub(super) fn generate_scalar_gelu(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    result_ty: TypeId,
) -> Result<(), CodegenError> {
    let Some(mode) = scalar_activation_mode(emitter.types, result_ty) else {
        return Err(CodegenError::not_yet(
            "Rust scalar `gelu` is not supported for this float width",
            Vec::new(),
        ));
    };
    let x = emitter.codegen.temp_name('a', receiver.id.0);
    match mode {
        ScalarActivationMode::DirectF64 => {
            emitter.writer.write(&format!("{{ let {x}: f64 = "));
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(&format!(
                "; (0.5 * {x}) * (1.0 + (0.7978845608028654 * ({x} + 0.044715 * (({x} * {x}) * {x}))).tanh()) }}"
            ));
        }
        ScalarActivationMode::WideF32 => {
            emitter.writer.write(&format!("{{ let {x}: f64 = ("));
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(&format!(
                ") as f64; ((0.5 * {x}) * (1.0 + (0.7978845608028654 * ({x} + 0.044715 * (({x} * {x}) * {x}))).tanh())) as f32 }}"
            ));
        }
        ScalarActivationMode::NarrowF32 => {
            emitter.writer.write(&format!("{{ let {x}: f32 = "));
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(&format!(
                "; (0.5f32 * {x}) * (1.0f32 + (((0.7978845608028654f32 * ({x} + 0.044715f32 * (({x} * {x}) * {x}))) as f64).tanh() as f32)) }}"
            ));
        }
    }
    Ok(())
}

/// Emit the SiLU activation (`x / (1 + exp(-x))`) on a scalar float, evaluating
/// the receiver once. Matches the MIR lowering formula and host f64 widening contract.
pub(super) fn generate_scalar_silu(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    result_ty: TypeId,
) -> Result<(), CodegenError> {
    let Some(mode) = scalar_activation_mode(emitter.types, result_ty) else {
        return Err(CodegenError::not_yet(
            "Rust scalar `silu` is not supported for this float width",
            Vec::new(),
        ));
    };
    let x = emitter.codegen.temp_name('a', receiver.id.0);
    match mode {
        ScalarActivationMode::DirectF64 => {
            emitter.writer.write(&format!("{{ let {x}: f64 = "));
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter
                .writer
                .write(&format!("; {x} / (1.0 + (-{x}).exp()) }}"));
        }
        ScalarActivationMode::WideF32 => {
            emitter.writer.write(&format!("{{ let {x}: f64 = ("));
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter
                .writer
                .write(&format!(") as f64; ({x} / (1.0 + (-{x}).exp())) as f32 }}"));
        }
        ScalarActivationMode::NarrowF32 => {
            emitter.writer.write(&format!("{{ let {x}: f32 = "));
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(&format!(
                "; {x} / (1.0f32 + (((-{x}) as f64).exp() as f32)) }}"
            ));
        }
    }
    Ok(())
}
