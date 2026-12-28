//! `littera` text conversions and the `Code` hint for TypeScript (D10.6).
//!
//! `littera` is a one-code-point JS string, and it means a one-letter string.
//! A number converts to its digits (`n ↦ ascii` is `String(n)`, `n ↦ littera`
//! fails outside 0–9); a littera parses as its digit; a `string` converts
//! only when it holds exactly one code point. `Code` reads (`codePointAt`) or
//! builds (`String.fromCodePoint`) the code point, failing above U+10FFFF and
//! on surrogates. Failable rows are immediately applied arrows that return
//! the `⊥` default or throw, matching the TypeScript narrowing contract.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::HirExpression;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Primitive, Type, TypeTable};

/// Whether `ty` is a single-scalar bounded text (`text<1>` or `ascii<1>`).
fn is_single_scalar_text(ty: &Type, types: &TypeTable) -> bool {
    matches!(
        ty,
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(types.get_index(*capacity), IndexExpr::Literal(1))
    )
}

/// Emit a D10.6 row; `Ok(false)` when the pair is not a `littera` text row.
pub(crate) fn try_write_littera_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty.map(|ty| codegen.types.get(ty)) else {
        return Ok(false);
    };
    let code = params
        .iter()
        .any(|param| radix_types::is_code_point_hint(codegen.resolve_symbol(*param)));
    let littera_target = is_single_scalar_text(target, codegen.types);
    match source_ty {
        src if is_single_scalar_text(src, codegen.types) && code => {
            writer.write("((");
            generate_expr(codegen, source, writer)?;
            writer.write(").codePointAt(0) as number)");
        }
        src if code && littera_target && is_integer(src) => {
            write_checked_arrow(
                codegen,
                source,
                "(v: number) => { if (!Number.isInteger(v) || v < 0 || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) { ",
                " } return String.fromCodePoint(v); }",
                "Number(",
                recovery,
                "integer to character code point failed",
                writer,
            )?;
        }
        src if is_integer(src) && matches!(target, Type::Primitive(Primitive::Ascii)) => {
            writer.write("String(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        src if is_integer(src) && littera_target => {
            write_checked_arrow(
                codegen,
                source,
                "(v: number) => { if (!Number.isInteger(v) || v < 0 || v > 9) { ",
                " } return String(v); }",
                "Number(",
                recovery,
                "integer to character conversion failed",
                writer,
            )?;
        }
        src if is_single_scalar_text(src, codegen.types) && is_integer(target) => {
            write_checked_arrow(
                codegen,
                source,
                "(c: string) => { if (!/^[0-9]$/.test(c)) { ",
                " } return c.charCodeAt(0) - 48; }",
                "(",
                recovery,
                "character to integer conversion failed",
                writer,
            )?;
        }
        Type::Primitive(Primitive::String) if littera_target => {
            write_checked_arrow(
                codegen,
                source,
                "(s: string) => { const scalars = [...s]; if (scalars.length !== 1) { ",
                " } return scalars[0]; }",
                "(",
                recovery,
                "text to character conversion failed",
                writer,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// `((<head> FAIL <tail>)(<arg_open> source))`, where FAIL returns the `⊥`
/// default or throws.
#[allow(clippy::too_many_arguments)]
fn write_checked_arrow(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    head: &str,
    tail: &str,
    arg_open: &str,
    recovery: Option<&HirExpression>,
    failure_message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((");
    writer.write(head);
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write(";");
    } else {
        writer.write(&format!(
            "throw __faberRaise({failure_message:?},70,false);"
        ));
    }
    writer.write(tail);
    writer.write(")(");
    writer.write(arg_open);
    generate_expr(codegen, source, writer)?;
    writer.write(")))");
    Ok(())
}

fn is_integer(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
        _ => false,
    }
}
