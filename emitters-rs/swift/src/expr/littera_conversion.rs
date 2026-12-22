//! `littera` text conversions and the `code` hint for Swift (D10.6).
//!
//! `littera` (Swift `Unicode.Scalar`) means a one-letter string. A number
//! converts to its digits (`n ↦ ascii` is its UTF-8 digit bytes, `n ↦
//! littera` fails outside 0–9); a scalar parses as its digit; a `String`
//! converts only when it holds exactly one scalar. `code` reads (`.value`) or
//! builds (`Unicode.Scalar(UInt32)`) the code point, failing above U+10FFFF
//! and on surrogates. Failable rows are closures that return the `⊥` default
//! or fail through `faberFail` with the conversion exit class, like the other Swift narrowing conversions.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::HirExpression;
use radix_types::{IndexExpr, Primitive, Type, TypeId};

use super::generate_expr;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SingleScalarKind {
    String,
    Ascii,
}

fn single_scalar_kind(codegen: &SwiftCodegen<'_>, ty: &Type) -> Option<SingleScalarKind> {
    match ty {
        Type::BoundedString { capacity }
            if matches!(codegen.types.get_index(*capacity), IndexExpr::Literal(1)) =>
        {
            Some(SingleScalarKind::String)
        }
        Type::BoundedAscii { capacity }
            if matches!(codegen.types.get_index(*capacity), IndexExpr::Literal(1)) =>
        {
            Some(SingleScalarKind::Ascii)
        }
        _ => None,
    }
}

fn write_scalar_read(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    kind: SingleScalarKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match kind {
        SingleScalarKind::String => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").unicodeScalars.first!");
        }
        SingleScalarKind::Ascii => {
            writer.write("String(decoding: ");
            generate_expr(codegen, source, writer)?;
            writer.write(", as: UTF8.self).unicodeScalars.first!");
        }
    }
    Ok(())
}

fn target_swift_type(kind: SingleScalarKind) -> &'static str {
    match kind {
        SingleScalarKind::String => "FaberBoundedString",
        SingleScalarKind::Ascii => "[UInt8]",
    }
}

fn write_scalar_wrap(kind: SingleScalarKind, scalar_ident: &str, writer: &mut CodeWriter) {
    match kind {
        SingleScalarKind::String => {
            writer.write("FaberBoundedString.store(String(");
            writer.write(scalar_ident);
            writer.write("))");
        }
        SingleScalarKind::Ascii => {
            writer.write("Array(String(");
            writer.write(scalar_ident);
            writer.write(").utf8)");
        }
    }
}

/// Emit a D10.6 row; `Ok(false)` when the pair is not a single-scalar text row.
pub(super) fn try_generate_littera_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty.map(|ty| codegen.ty(ty)) else {
        return Ok(false);
    };
    let target = codegen.ty(target_ty);
    let code = params
        .iter()
        .any(|param| radix_types::is_code_point_hint(codegen.resolve_symbol(*param)));
    let source_scalar = single_scalar_kind(codegen, source_ty);
    let target_scalar = single_scalar_kind(codegen, target);
    match (source_ty, source_scalar, target_scalar) {
        (_, Some(src_kind), _) if code => {
            write_scalar_read(codegen, source, src_kind, writer)?;
            writer.write(".value");
        }
        (src, _, Some(dst_kind)) if code && is_integer(src) => {
            let swift_ty = target_swift_type(dst_kind);
            writer.write("({ () -> ");
            writer.write(swift_ty);
            writer.write(" in let v = Int64(clamping: ");
            generate_expr(codegen, source, writer)?;
            writer
                .write("); guard v >= 0, v <= 0x10FFFF, let s = Unicode.Scalar(UInt32(v)) else { ");
            write_failure(
                codegen,
                recovery,
                "integer to character code point failed",
                writer,
            )?;
            writer.write(" }; return ");
            write_scalar_wrap(dst_kind, "s", writer);
            writer.write(" })()");
        }
        (src, _, _) if is_integer(src) && matches!(target, Type::Primitive(Primitive::Ascii)) => {
            writer.write("Array(String(");
            generate_expr(codegen, source, writer)?;
            writer.write(").utf8)");
        }
        (src, _, Some(dst_kind)) if is_integer(src) => {
            let swift_ty = target_swift_type(dst_kind);
            writer.write("({ () -> ");
            writer.write(swift_ty);
            writer.write(" in let v = Int64(clamping: ");
            generate_expr(codegen, source, writer)?;
            writer.write("); guard v >= 0, v <= 9 else { ");
            write_failure(
                codegen,
                recovery,
                "integer to character conversion failed",
                writer,
            )?;
            writer.write(" }; return ");
            write_scalar_wrap(dst_kind, "Unicode.Scalar(UInt8(48 + v))", writer);
            writer.write(" })()");
        }
        (_, Some(src_kind), _) if is_integer(target) => {
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            writer.write("({ () -> ");
            writer.write(&swift_ty);
            writer.write(" in let v = ");
            write_scalar_read(codegen, source, src_kind, writer)?;
            writer.write(".value; guard v >= 48, v <= 57 else { ");
            write_failure(
                codegen,
                recovery,
                "character to integer conversion failed",
                writer,
            )?;
            writer.write(" }; return ");
            writer.write(&swift_ty);
            writer.write("(v - 48) })()");
        }
        (Type::Primitive(Primitive::String), _, Some(dst_kind)) => {
            let swift_ty = target_swift_type(dst_kind);
            writer.write("({ () -> ");
            writer.write(swift_ty);
            writer.write(" in let scalars = (");
            generate_expr(codegen, source, writer)?;
            writer.write(
                ").unicodeScalars; guard let first = scalars.first, \
                 scalars.index(after: scalars.startIndex) == scalars.endIndex else { ",
            );
            write_failure(
                codegen,
                recovery,
                "text to character conversion failed",
                writer,
            )?;
            writer.write(" }; return ");
            write_scalar_wrap(dst_kind, "first", writer);
            writer.write(" })()");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_failure(
    codegen: &SwiftCodegen<'_>,
    recovery: Option<&HirExpression>,
    failure_message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr(codegen, fallback, writer)?;
    } else {
        writer.write(&format!("faberFail({failure_message:?}, 65)"));
    }
    Ok(())
}

fn is_integer(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
        _ => false,
    }
}
