//! A length refinement changes the store boundary, not the slice carrier.

use super::{
    generate_expr, generate_expr_for_go_type, generate_typed_array_expr, normalize_receiver_type,
};
use crate::{GoCodegen, types::type_to_go};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::{Type, TypeId};

pub(super) fn write_checked(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    recovery: Option<&HirExpression>,
    explicit: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Type::RangedArray { element, min, max } =
        normalize_receiver_type(codegen.types.get(target), codegen.types)
    else {
        return Ok(false);
    };
    let go_ty = ranged_carrier(codegen, source, *element, target)?;
    let loud = explicit && recovery.is_none() && codegen.take_loud_exit(source);
    if loud {
        writer.write(&format!("func() ({go_ty}, error) {{ src := "));
    } else {
        writer.write(&format!("func() {go_ty} {{ src := "));
    }
    if let HirExpressionKind::Array(elements) = &source.kind {
        generate_typed_array_expr(codegen, *element, None, elements, writer)?;
    } else {
        super::generate_narrowed_use_expr(codegen, source, writer)?;
    }
    // Cast the length, rather than the limits: a valid type-level bound can
    // exceed Go's signed machine int, even though the live length cannot.
    writer.write(&format!("; if uint64(len(src)) < {min}"));
    if let Some(max) = max {
        writer.write(&format!(" || uint64(len(src)) > {max}"));
    }
    writer.write(" { ");
    const MESSAGE: &str = "list to ranged list conversion failed";
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, fallback, target, writer)?;
    } else if loud {
        writer.write(&format!("return nil, fmt.Errorf({MESSAGE:?})"));
    } else {
        writer.write(&crate::trap_form::conversion_fail(codegen, MESSAGE));
    }
    writer.write(" }; return ");
    if explicit {
        writer.write(&format!("append({go_ty}{{}}, src...)"));
    } else {
        writer.write("src");
    }
    writer.write(if loud { ", nil }()" } else { " }()" });
    Ok(true)
}

/// Go carrier of a ranged list. A call-site check can still name the callee's
/// type parameter (`[]T`) after the argument has a concrete element; spell
/// that element so the check is valid at the call, outside the function.
fn ranged_carrier(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    element: TypeId,
    target: TypeId,
) -> Result<String, CodegenError> {
    if let Type::Param(_) = codegen.types.get(element)
        && let Some(concrete) = source.ty.and_then(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Array(elem)
                | Type::Cursor(elem)
                | Type::BoundedArray { element: elem, .. }
                | Type::RangedArray { element: elem, .. } => Some(*elem),
                _ => None,
            }
        })
        && !matches!(codegen.types.get(concrete), Type::Param(_))
    {
        return Ok(format!("[]{}", type_to_go(codegen, concrete)?));
    }
    type_to_go(codegen, target)
}

/// A refinement erases to a slice, but converting it to a plain list copies it.
pub(super) fn write_plain_copy(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(
        super::normalized_source_type(source, codegen.types),
        Some(Type::RangedArray { .. })
    ) || !matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Array(_)
    ) {
        return Ok(false);
    }
    writer.write(&format!("append({}{{}}, ", type_to_go(codegen, target)?));
    generate_expr(codegen, source, writer)?;
    writer.write("...)");
    Ok(true)
}
