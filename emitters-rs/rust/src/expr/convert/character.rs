//! HIR → Rust `littera` text conversions and the `code` hint (D10.6).
//!
//! `littera` (Rust `char`) means a one-letter string. A number converts to
//! its digits (`char::from_digit`); a `char` parses as its digit
//! (`to_digit`); a `String` converts only when it holds exactly one scalar.
//! `code` reads (`as u32`) or builds (`char::from_u32`) the code point. The
//! failable rows produce an `Option<char>` / `Option<W>` and finish through
//! the shared option outcome (`⊥` default, `?` propagation, or `expect`).

use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, Symbol, Type, TypeId,
    begin_handled_conversion_match, type_to_rust, write_option_conversion_outcome,
};

/// Emit a D10.6 row; `Ok(false)` when the pair is not a `littera` text row.
pub(super) fn try_emit_character_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target_id: TypeId,
    target: &Type,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let code = params
        .iter()
        .any(|param| radix_types::is_code_point_hint(emitter.codegen.resolve_symbol(*param)));
    let scalar = super::super::is_scalar_char_carrier(emitter, source);
    if scalar && is_integer(target) {
        let width = type_to_rust(emitter.codegen, target_id, emitter.types);
        let radix = super::scalar::radix_hint(emitter.codegen, params).unwrap_or(10);
        emit_option(
            emitter,
            recovery,
            "character to integer conversion failed",
            |e| {
                if code {
                    e.writer.write("Some(");
                    super::super::generate_postfix_receiver(e, source)?;
                    e.writer.write(&format!(" as {width})"));
                } else {
                    super::super::generate_postfix_receiver(e, source)?;
                    e.writer
                        .write(&format!(".to_digit({radix}).map(|digit| digit as {width})"));
                }
                Ok(())
            },
        )?;
        return Ok(true);
    }
    if scalar && is_single_scalar_text(target, emitter.types) {
        emit_option(
            emitter,
            recovery,
            "text to character conversion failed",
            |e| {
                e.writer.write("Some(");
                e.expr(source)?;
                e.writer.write(")");
                write_char_option_to_target(e, target);
                Ok(())
            },
        )?;
        return Ok(true);
    }
    match (source_ty, target) {
        (src, tgt)
            if code
                && is_single_scalar_text(src, emitter.types)
                && matches!(
                    tgt,
                    Type::SizedNumeric(Primitive::Int, _)
                        | Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                ) =>
        {
            let width = type_to_rust(emitter.codegen, target_id, emitter.types);
            emit_option(emitter, recovery, "character to code point failed", |e| {
                e.writer.write("faber::textus::single_scalar(&(");
                super::super::generate_postfix_receiver(e, source)?;
                e.writer.write(")).map(|__ch| __ch as ");
                e.writer.write(&width);
                e.writer.write(")");
                Ok(())
            })?;
        }
        (src, tgt) if code && is_integer(src) && is_single_scalar_text(tgt, emitter.types) => {
            emit_option(
                emitter,
                recovery,
                "integer to character code point failed",
                |e| {
                    e.writer.write("u32::try_from(");
                    e.expr(source)?;
                    e.writer.write(").ok().and_then(char::from_u32)");
                    write_char_option_to_target(e, tgt);
                    Ok(())
                },
            )?;
        }
        (src, Type::Primitive(Primitive::Ascii)) if is_integer(src) => {
            emitter.writer.write("faber::Ascii::new(&");
            super::super::generate_postfix_receiver(emitter, source)?;
            emitter.writer.write(".to_string())");
        }
        (src, tgt) if is_integer(src) && is_single_scalar_text(tgt, emitter.types) => {
            emit_option(
                emitter,
                recovery,
                "integer to character conversion failed",
                |e| {
                    e.writer.write("u32::try_from(");
                    e.expr(source)?;
                    e.writer
                        .write(").ok().and_then(|digit| char::from_digit(digit, 10))");
                    write_char_option_to_target(e, tgt);
                    Ok(())
                },
            )?;
        }
        (src, tgt) if is_single_scalar_text(src, emitter.types) && is_integer(tgt) => {
            let width = type_to_rust(emitter.codegen, target_id, emitter.types);
            let radix = super::scalar::radix_hint(emitter.codegen, params).unwrap_or(10);
            emit_option(
                emitter,
                recovery,
                "character to integer conversion failed",
                |e| {
                    e.writer.write("faber::textus::single_scalar(&(");
                    super::super::generate_postfix_receiver(e, source)?;
                    e.writer.write(&format!(
                        ")).and_then(|__ch| __ch.to_digit({radix})).map(|digit| digit as "
                    ));
                    e.writer.write(&width);
                    e.writer.write(")");
                    Ok(())
                },
            )?;
        }
        (Type::Primitive(Primitive::String), tgt) if is_single_scalar_text(tgt, emitter.types) => {
            emit_option(
                emitter,
                recovery,
                "text to character conversion failed",
                |e| {
                    e.writer.write("{ let mut scalars = (");
                    e.expr(source)?;
                    e.writer
                        .write(").chars(); scalars.next().filter(|_| scalars.next().is_none()) }");
                    write_char_option_to_target(e, tgt);
                    Ok(())
                },
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_char_option_to_target(emitter: &mut ExprEmitter<'_, '_>, target: &Type) {
    match target {
        Type::BoundedString { .. } => {
            emitter.writer.write(
                ".and_then(|__ch| { let mut __b = [0u8; 4]; faber::TextusN::<1>::new(__ch.encode_utf8(&mut __b)).ok() })",
            );
        }
        Type::BoundedAscii { .. } => {
            emitter.writer.write(
                ".filter(char::is_ascii).map(|__ch| { let mut __b = [0u8; 4]; faber::Ascii::new(__ch.encode_utf8(&mut __b)) })",
            );
        }
        _ => {}
    }
}

fn is_single_scalar_text(ty: &Type, types: &radix_types::TypeTable) -> bool {
    matches!(
        ty,
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(types.get_index(*capacity), radix_types::IndexExpr::Literal(1))
    )
}

fn is_integer(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
        _ => false,
    }
}

fn emit_option(
    emitter: &mut ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
    failure_message: &str,
    body: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("(");
    body(emitter)?;
    emitter.writer.write(")");
    write_option_conversion_outcome(emitter, mark, recovery, failure_message)
}

#[cfg(test)]
#[path = "character_test.rs"]
mod tests;
