//! Vector method lowering for the Swift backend.
//!
//! Faber's `vector<T, size N>` lowers to Swift `[T]`, which has no native
//! `dot`, `cross`, `addita`/`subtracta`/`multiplicata`/`divisa`, coordinate fields,
//! `norm`, `normalize`, or `longitudo` members. This module lowers those
//! receiver calls to inline Swift closures and array expressions.

use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirCallArg, HirExpression};
use radix_intrinsics::IntrinsicId;
use radix_types::{IndexExpr, IndexId, Type, TypeId};

use super::{generate_expr, generate_narrowed_use_expr};

/// Peel access markers, aliases, and refs to a vector's element type and width.
pub(super) fn vector_type_parts(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<(TypeId, IndexId)> {
    let mut ty = codegen.types.peel_access_marker(ty?).1;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Vector(element, width) => return Some((*element, *width)),
            _ => return None,
        }
    }
}

fn literal_vector_width(codegen: &SwiftCodegen<'_>, width: IndexId) -> Option<u8> {
    match codegen.types.get_index(width) {
        IndexExpr::Literal(w) => u8::try_from(*w).ok(),
        _ => None,
    }
}

fn vector_coordinate_lane(ch: char) -> Option<usize> {
    match ch {
        'x' => Some(0),
        'y' => Some(1),
        'z' => Some(2),
        'w' => Some(3),
        _ => None,
    }
}

/// Lower a method call on a `Type::Vector` receiver to Swift.
pub(super) fn generate_vector_method_call(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    element: TypeId,
    width: IndexId,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let elem_swift = type_to_swift(codegen, element)?;
    let literal_width = literal_vector_width(codegen, width);
    match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::Length), _) if args.is_empty() => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".count");
        }
        // `dot` is not lowered here: `glyph_product::try_generate_method` claims
        // every `vector.dot(vector)` call first, because the contraction needs the
        // exact-integer accumulator and the decimal refusal
        // (`swift_glyph_decimal_unsupported`) the glyph product owns.
        (Some(IntrinsicId::Cross), _) if args.len() == 1 => {
            let Some(w) = literal_width else {
                return Err(CodegenError {
                    message: "Swift vector cross product requires concrete vector width".to_owned(),
                    args: vec![DiagnosticArg::new(
                        "issue",
                        "swift_vector_cross_requires_concrete_width",
                    )],
                });
            };
            if w != 3 {
                return Err(CodegenError {
                    message: "Swift vector cross product requires width 3".to_owned(),
                    args: vec![DiagnosticArg::new(
                        "issue",
                        "swift_vector_cross_requires_width_3",
                    )],
                });
            }
            writer.write(&format!(
                "({{ () -> [{elem_swift}] in let __left: [{elem_swift}] = "
            ));
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(&format!("; let __right: [{elem_swift}] = "));
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write("; return [__left[1] * __right[2] - __left[2] * __right[1], __left[2] * __right[0] - __left[0] * __right[2], __left[0] * __right[1] - __left[1] * __right[0]] })()");
        }
        (Some(IntrinsicId::Added), _) | (_, "added") if args.len() == 1 => {
            write_vector_elementwise(codegen, receiver, &args[0].expr, &elem_swift, "+", writer)?;
        }
        (Some(IntrinsicId::Subtracted), _)
        | (Some(IntrinsicId::Subtract), _)
        | (_, "subtracted")
            if args.len() == 1 =>
        {
            write_vector_elementwise(codegen, receiver, &args[0].expr, &elem_swift, "-", writer)?;
        }
        (Some(IntrinsicId::Multiplied), _)
        | (Some(IntrinsicId::Multiply), _)
        | (_, "multiplied")
            if args.len() == 1 =>
        {
            write_vector_elementwise(codegen, receiver, &args[0].expr, &elem_swift, "*", writer)?;
        }
        (Some(IntrinsicId::Divided), _) | (Some(IntrinsicId::Divide), _) | (_, "divided")
            if args.len() == 1 =>
        {
            write_vector_elementwise(codegen, receiver, &args[0].expr, &elem_swift, "/", writer)?;
        }
        (Some(IntrinsicId::Maximum), _) if args.len() == 1 => {
            write_vector_extremum(codegen, receiver, &args[0].expr, &elem_swift, "max", writer)?;
        }
        (Some(IntrinsicId::Minimum), _) if args.len() == 1 => {
            write_vector_extremum(codegen, receiver, &args[0].expr, &elem_swift, "min", writer)?;
        }
        (Some(IntrinsicId::Norm), _) if args.is_empty() => {
            writer.write(&format!(
                "({{ () -> {elem_swift} in let __v: [{elem_swift}] = "
            ));
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; return __v.reduce(0) { $0 + ($1 * $1) }.squareRoot() })()");
        }
        (Some(IntrinsicId::Normalize), _) if args.is_empty() => {
            writer.write(&format!(
                "({{ () -> [{elem_swift}] in let __v: [{elem_swift}] = "
            ));
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(&format!(
                "; let __n: {elem_swift} = __v.reduce(0) {{ $0 + ($1 * $1) }}.squareRoot(); return __n == 0 ? Array(repeating: 0, count: __v.count) : __v.map {{ $0 / __n }} }})()"
            ));
        }
        (Some(IntrinsicId::Create), _) if args.is_empty() => {
            let Some(w) = literal_width else {
                return Err(CodegenError {
                    message: "Swift vector crea requires concrete vector width".to_owned(),
                    args: vec![DiagnosticArg::new(
                        "issue",
                        "swift_vector_crea_requires_concrete_width",
                    )],
                });
            };
            writer.write(&format!("Array<{elem_swift}>(repeating: 0, count: {w})"));
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("Swift does not lower vector method `{method_name}`"),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_vector_method_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

fn write_vector_elementwise(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    elem_swift: &str,
    op: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_trap_helpers.set(true);
    writer.write(&format!(
        "({{ () -> [{elem_swift}] in let __left: [{elem_swift}] = "
    ));
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(&format!("; let __right: [{elem_swift}] = "));
    generate_expr(codegen, arg, writer)?;
    writer.write(&format!(
        "; if __left.count != __right.count {{ faberFail(\"list elementwise length mismatch\", 70) }}; return zip(__left, __right).map {{ $0 {op} $1 }} }})()"
    ));
    Ok(())
}

fn write_vector_extremum(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    elem_swift: &str,
    fn_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_trap_helpers.set(true);
    writer.write(&format!(
        "({{ () -> [{elem_swift}] in let __left: [{elem_swift}] = "
    ));
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(&format!("; let __right: [{elem_swift}] = "));
    generate_expr(codegen, arg, writer)?;
    writer.write(&format!(
        "; if __left.count != __right.count {{ faberFail(\"vector length mismatch\", 70) }}; return zip(__left, __right).map {{ Swift.{fn_name}($0, $1) }} }})()"
    ));
    Ok(())
}

pub(super) fn write_vector_coordinates(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    width: IndexId,
    pattern: &str,
    elem: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = literal_vector_width(codegen, width).unwrap_or_default();
    let elem_swift = type_to_swift(codegen, elem)?;
    let lanes = pattern
        .chars()
        .map(vector_coordinate_lane)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| CodegenError {
            message: "Swift vector coordinate contains an unknown lane".to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "swift_vector_coordinate_unknown_lane",
            )],
        })?;
    if !(1..=4).contains(&width)
        || !(1..=4).contains(&lanes.len())
        || lanes.iter().any(|&lane| lane >= width as usize)
    {
        return Err(CodegenError {
            message: "Swift vector coordinate pattern width mismatch".to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "swift_vector_coordinate_width_mismatch",
            )],
        });
    }
    if let [lane] = lanes.as_slice() {
        writer.write("(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(&format!(")[{lane}]"));
        return Ok(());
    }
    writer.write(&format!(
        "({{ () -> [{elem_swift}] in let __v: [{elem_swift}] = "
    ));
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write("; return [");
    for (idx, lane) in lanes.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&format!("__v[{lane}]"));
    }
    writer.write("] })()");
    Ok(())
}

#[cfg(test)]
#[path = "vector_test.rs"]
mod tests;
