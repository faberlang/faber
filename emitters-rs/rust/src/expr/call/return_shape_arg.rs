//! The trailing result-shape argument of a call to a generic tensor-returning
//! function (see `crate::return_shape`).
//!
//! The shape is read off the call's own result type, which the checker has
//! instantiated: `let tensor<int, [4]> t ← tensor.construct(ys)` passes
//! `&[Some(4)]`, an inferred extent passes `None`, and a call inside another
//! function that takes a result shape forwards that function's argument.

use super::{CodegenError, ExprEmitter, HirExpression, Type, TypeId, type_from_id};
use crate::list_tensor_conversion::shape_reads_in_scope_bindings;
use radix_types::IndexExpr;

fn unsupported(message: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_return_shape_unsupported",
        )],
    }
}

/// A valid feature this crate has not implemented yet.
fn not_yet(message: &str) -> CodegenError {
    CodegenError::not_yet(
        message.to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_return_shape_unsupported",
        )],
    )
}

/// Write the `&[Option<i64>]` operand for a call whose result type is
/// `result_ty`. `witness` is any expression of the call, used only to anchor
/// extent reads.
pub(super) fn write_return_shape_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    result_ty: Option<TypeId>,
    witness: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Some(result_ty) = result_ty else {
        return Err(unsupported(
            "the call's result type is unavailable, so its tensor shape cannot be passed to the callee",
        ));
    };
    let Type::Tensor(_, shape) = type_from_id(result_ty, emitter.types) else {
        return Err(unsupported(
            "a call that takes a result shape must produce a tensor",
        ));
    };
    if let Some(name) = crate::return_shape::single_param_shape(shape, emitter.types)
        && let Some((ident, size)) = emitter.codegen.current_return_shape()
        && size == name
    {
        emitter.writer.write(&ident);
        return Ok(());
    }
    let dims = match emitter.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![shape],
    };
    emitter.writer.write("&[");
    for (axis, dim) in dims.iter().enumerate() {
        if axis > 0 {
            emitter.writer.write(", ");
        }
        match emitter.types.get_index(*dim) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => emitter.writer.write("None"),
            _ if shape_reads_in_scope_bindings(*dim, emitter.types) => {
                let Some(witness) = witness else {
                    return Err(not_yet(
                        "a runtime tensor extent needs an argument to anchor its read",
                    ));
                };
                emitter.writer.write("Some(");
                super::write_shape_dimension_i64(emitter, *dim, witness, None)?;
                emitter.writer.write(")");
            }
            _ => {
                return Err(not_yet(
                    "the call's tensor shape has an extent with no Rust runtime source",
                ));
            }
        }
    }
    emitter.writer.write("]");
    Ok(())
}
