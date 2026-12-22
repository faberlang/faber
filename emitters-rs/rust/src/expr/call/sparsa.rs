//! Sparse tensor receiver intrinsic lowering for Rust.
//!
//! Sparse tensors share the tensor index-vector boundary, but their storage
//! semantics and runtime errors are separate from dense `Tensor<T>`.

use super::{
    CodegenError, ExprEmitter, HirCallArg, HirExpression, TypeId, write_list_i64_arg,
    write_tensor_result_outcome,
};
use crate::intrinsics::{IntrinsicId, MethodIntrinsic};

pub(super) fn generate_sparsa_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    match entry.id() {
        Some(IntrinsicId::Get) => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".accipe(&");
            write_list_i64_arg(emitter, &args[0].expr)?;
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_sparsa::ERR_ACCIPE_INVALID_INDEX,
            )?;
        }
        Some(IntrinsicId::Set) => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".ponde(&");
            write_list_i64_arg(emitter, &args[0].expr)?;
            emitter.writer.write(", ");
            emitter.expr_as_type(&args[1].expr, elem_ty)?;
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_sparsa::ERR_PONDE_INVALID_INDEX,
            )?;
        }
        Some(IntrinsicId::Length) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".longitudo()");
        }
        Some(IntrinsicId::Shape) => {
            super::intrinsics::write_shape_list(emitter, receiver, result_ty)?
        }
        Some(IntrinsicId::CountNonzero) => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".nonnihil()");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_sparsa::ERR_NON_NULL_COUNT_OVERFLOW,
            )?;
        }
        Some(IntrinsicId::Densify) => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".densata()");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_sparsa::ERR_ELEMENT_COUNT_OVERFLOW,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}
