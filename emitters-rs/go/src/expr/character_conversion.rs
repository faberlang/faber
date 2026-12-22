//! `littera` text conversions and the `code` hint for the Go backend (D10.6).
//!
//! `littera` (Go `rune`) means a one-letter string. A number converts to its
//! digits (`n ↦ ascii` is `fmt.Sprint`, `n ↦ littera` fails outside 0–9); a
//! rune parses as its digit; a `string` converts only when it holds exactly
//! one rune. `code` reads (`uint32`) or builds the code point, failing above
//! U+10FFFF and on surrogates. Failable rows are closures that return the
//! `⊥` default or panic, like the other Go narrowing conversions.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Emit a D10.6 row; `Ok(false)` when the pair is not a `littera` text row.
pub(super) fn try_generate_littera_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    else {
        return Ok(false);
    };
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);
    let code = params
        .iter()
        .any(|param| radix_types::is_code_point_hint(codegen.resolve_symbol(*param)));
    let littera_target = is_single_scalar_text_type(target_ty, codegen.types);
    match source_ty {
        src if code && is_single_scalar_text_type(src, codegen.types) => {
            writer.write("uint32([]rune(");
            generate_expr(codegen, source, writer)?;
            writer.write(")[0])");
        }
        src if code && littera_target && is_integer(src) => {
            writer.write("func() string { v := int64(");
            generate_expr(codegen, source, writer)?;
            writer.write("); if v < 0 || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF) { ");
            convert::generate_conversion_failure_result(
                codegen,
                recovery,
                writer,
                "integer to character code point failed",
            )?;
            writer.write(" }; return string(rune(v)) }()");
        }
        src if is_integer(src) && matches!(target_ty, Type::Primitive(Primitive::Ascii)) => {
            writer.write("fmt.Sprint(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        src if is_integer(src) && littera_target => {
            writer.write("func() string { v := int64(");
            generate_expr(codegen, source, writer)?;
            writer.write("); if v < 0 || v > 9 { ");
            convert::generate_conversion_failure_result(
                codegen,
                recovery,
                writer,
                "integer to character conversion failed",
            )?;
            writer.write(" }; return string(rune('0' + v)) }()");
        }
        src if is_single_scalar_text_type(src, codegen.types) && is_integer(target_ty) => {
            let go_ty = types::type_to_go(codegen, target)?;
            writer.write("func() ");
            writer.write(&go_ty);
            writer.write(" { v := []rune(");
            generate_expr(codegen, source, writer)?;
            writer.write("); if len(v) != 1 || v[0] < '0' || v[0] > '9' { ");
            convert::generate_conversion_failure_result(
                codegen,
                recovery,
                writer,
                "character to integer conversion failed",
            )?;
            writer.write(" }; return ");
            writer.write(&go_ty);
            writer.write("(v[0] - '0') }()");
        }
        Type::Primitive(Primitive::String) if littera_target => {
            writer.write("func() string { v := []rune(");
            generate_expr(codegen, source, writer)?;
            writer.write("); if len(v) != 1 { ");
            convert::generate_conversion_failure_result(
                codegen,
                recovery,
                writer,
                "text to character conversion failed",
            )?;
            writer.write(" }; return string(v[0]) }()");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn is_integer(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
        _ => false,
    }
}
