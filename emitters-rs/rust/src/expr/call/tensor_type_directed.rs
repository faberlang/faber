//! Rust lowering for compiler-owned tensor type-directed construction and reshape.
//!
//! Owns `tensor.creata`, `tensor.structa`, and `.formata` codegen. The type
//! argument must be a complete tensor type (element + concrete shape).

use super::super::super::types::type_to_rust;
use super::super::conversion_outcome::{ResultAbort, write_result_conversion_outcome_at};
use super::write_tensor_result_outcome;
use super::{CodegenError, ExprEmitter, Symbol, TypeId};
use crate::list_tensor_conversion::LIST_TO_TENSOR_STRUCTURE_COUNT_MSG;
use crate::runtime_contract_tensor::ERR_CREA_INVALID_SHAPE;
use crate::runtime_contract_tensor::ERR_FORMA_RESHAPE_COUNT;
use crate::tensor_type_directed_policy::complete_tensor_type;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::IntrinsicId;

pub(super) fn try_generate_tensor_type_directed_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let method_name = emitter.codegen.resolve_symbol(method);
    if let HirExpressionKind::Path(module_def_id) = &receiver.kind
        && emitter.codegen.resolve_def(*module_def_id) == "tensor"
    {
        match method_name {
            "creata" if type_args.len() == 1 && args.len() == 1 => {
                return generate_tensor_creata(emitter, type_args[0], &args[0]);
            }
            "structa" if type_args.len() == 1 && args.len() == 1 => {
                return generate_tensor_structa(emitter, type_args[0], &args[0]);
            }
            _ => {}
        }
    }

    if IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::View)
        && type_args.len() == 1
        && args.is_empty()
    {
        return generate_tensor_formata(emitter, receiver, type_args[0]);
    }

    Ok(false)
}

fn write_literal_shape(emitter: &mut ExprEmitter<'_, '_>, dims: &[i64]) {
    emitter.writer.write("&[");
    for (index, dim) in dims.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(&dim.to_string());
    }
    emitter.writer.write("]");
}

fn generate_tensor_creata(
    emitter: &mut ExprEmitter<'_, '_>,
    tensor_ty: TypeId,
    fill_arg: &HirCallArg,
) -> Result<bool, CodegenError> {
    let Some(complete) = complete_tensor_type(tensor_ty, emitter.types) else {
        return Err(CodegenError {
            message: "tensor.creata type argument must be a complete tensor type".to_owned(),
            args: Vec::new(),
        });
    };
    let elem_rust = type_to_rust(emitter.codegen, complete.elem, emitter.types);
    let packed = crate::types::packed_tensor_element_width(complete.elem, emitter.types);
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    if let Some((bits, carrier)) = packed {
        // The bit-packed carrier fills whole rows with the masked value.
        emitter.writer.write(&format!(
            "faber::TensorPacked::crea::<{carrier}>({bits}_u8, "
        ));
        write_literal_shape(emitter, &complete.dims);
        emitter.writer.write(", ");
        emitter.expr_as_type(&fill_arg.expr, complete.elem)?;
        emitter.writer.write(")");
    } else {
        emitter.writer.write("faber::Tensor::<");
        emitter.writer.write(&elem_rust);
        emitter.writer.write(">::crea(");
        write_literal_shape(emitter, &complete.dims);
        emitter.writer.write(", ");
        emitter.expr_as_type(&fill_arg.expr, complete.elem)?;
        emitter.writer.write(")");
    }
    write_tensor_result_outcome(emitter, mark, ERR_CREA_INVALID_SHAPE)?;
    Ok(true)
}

fn generate_tensor_structa(
    emitter: &mut ExprEmitter<'_, '_>,
    tensor_ty: TypeId,
    data_arg: &HirCallArg,
) -> Result<bool, CodegenError> {
    let Some(complete) = complete_tensor_type(tensor_ty, emitter.types) else {
        return Err(CodegenError {
            message: "tensor.structa type argument must be a complete tensor type".to_owned(),
            args: Vec::new(),
        });
    };
    let elem_rust = type_to_rust(emitter.codegen, complete.elem, emitter.types);
    let packed = crate::types::packed_tensor_element_width(complete.elem, emitter.types);
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    if let Some((bits, carrier)) = packed {
        emitter.writer.write(&format!(
            "faber::TensorPacked::from_flat::<{carrier}>({bits}_u8, &("
        ));
        if let Some(list_ty) = data_arg.expr.ty {
            emitter.expr_as_type(&data_arg.expr, list_ty)?;
        } else {
            emitter.expr(&data_arg.expr)?;
        }
        emitter.writer.write("), ");
        write_literal_shape(emitter, &complete.dims);
        emitter.writer.write(")");
    } else {
        emitter.writer.write("faber::Tensor::<");
        emitter.writer.write(&elem_rust);
        emitter.writer.write(">::structa(");
        if let Some(list_ty) = data_arg.expr.ty {
            emitter.expr_as_type(&data_arg.expr, list_ty)?;
        } else {
            emitter.expr(&data_arg.expr)?;
        }
        emitter.writer.write(", ");
        write_literal_shape(emitter, &complete.dims);
        emitter.writer.write(")");
    }
    // The runtime names its own structa failure without the `structa` word;
    // `tensor/method-errors.fab` expects the labelled text, so keep the label.
    write_result_conversion_outcome_at(
        emitter,
        mark,
        None,
        LIST_TO_TENSOR_STRUCTURE_COUNT_MSG,
        ResultAbort::Ok,
    )?;
    Ok(true)
}

fn generate_tensor_formata(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    tensor_ty: TypeId,
) -> Result<bool, CodegenError> {
    let Some(complete) = complete_tensor_type(tensor_ty, emitter.types) else {
        return Err(CodegenError {
            message: "formata type argument must be a complete tensor type".to_owned(),
            args: Vec::new(),
        });
    };
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use(receiver)?;
    if crate::types::packed_tensor_element_width(complete.elem, emitter.types).is_some() {
        emitter.writer.write(".reshape(");
    } else {
        emitter.writer.write(".forma(");
    }
    write_literal_shape(emitter, &complete.dims);
    emitter.writer.write(")");
    write_tensor_result_outcome(emitter, mark, ERR_FORMA_RESHAPE_COUNT)?;
    Ok(true)
}
