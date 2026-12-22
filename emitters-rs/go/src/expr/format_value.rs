//! `value ¶ "spec"` expression emission for the Go backend (D2.1).
//!
//! Each site calls one `rt.Format*` renderer of the `faber/rt` runtime package
//! (spelled from the canonical table) with the spec decomposed into a
//! `rt.FormatSpec` literal. Typecheck validated the spec; a re-parse mismatch
//! is a codegen error, never a guess.

use super::convert::generate_instans_format_expr;
use super::generate_expr;
use crate::GoCodegen;
use radix_codegen_shared::runtime_api::{
    FORMAT_DECIMAL, FORMAT_FLOAT, FORMAT_INSTANS, FORMAT_INT, FORMAT_MAGNUS, FORMAT_SIGNED,
    FORMAT_SPEC, FORMAT_TEXT,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::HirExpression;
use radix_lexer::Symbol;
use radix_types::format_spec::{
    FormatAlign, FormatKind, FormatSpec, FormatSubject, InstansPreset, LayoutSpec, format_subject,
    parse_format_spec,
};
use radix_types::{NumericWidth, Primitive, Type};

fn format_error(message: &str) -> CodegenError {
    CodegenError {
        message: format!("¶ format: {message}"),
        args: Vec::new(),
    }
}

fn spec_literal(
    codegen: &GoCodegen<'_>,
    spec: &LayoutSpec,
    default_align: FormatAlign,
) -> Result<String, CodegenError> {
    let align = match spec.align.unwrap_or(default_align) {
        FormatAlign::Left => '<',
        FormatAlign::Right => '>',
        FormatAlign::Center => '^',
    };
    let kind = match spec.kind {
        Some(FormatKind::Decimal) => 'd',
        Some(FormatKind::UpperHex) => 'X',
        Some(FormatKind::Hex) => 'x',
        Some(FormatKind::Binary) => 'b',
        Some(FormatKind::Octal) => 'o',
        Some(FormatKind::Scientific) => 'e',
        None => ' ',
    };
    let precision = spec
        .precision
        .map_or(-1, |p| i64::try_from(p).unwrap_or(i64::MAX));
    Ok(format!(
        "{}{{Fill: {:?}, Align: {align:?}, Plus: {}, Zero: {}, Width: {}, Precision: {precision}, Kind: {kind:?}}}",
        codegen.rt_helper(&FORMAT_SPEC)?,
        spec.fill,
        spec.plus,
        spec.zero,
        spec.width.unwrap_or(0),
    ))
}

pub(super) fn generate_format_expr(
    codegen: &GoCodegen<'_>,
    value: &HirExpression,
    spec: Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let parsed = parse_format_spec(codegen.interner.resolve(spec))
        .map_err(|_| format_error("spec did not parse"))?;
    let subject = value.ty.map_or(FormatSubject::Unsupported, |ty| {
        format_subject(codegen.types, ty)
    });
    match (subject, parsed) {
        // Ruling 42: an `inf` takes the signed integer specs over `*big.Int`.
        (FormatSubject::Signed, FormatSpec::Layout(layout))
            if super::inf::is_inf_expr(codegen, value) =>
        {
            writer.write(&codegen.rt_helper(&FORMAT_MAGNUS)?);
            writer.write("(");
            super::inf::write_operand(codegen, value, writer)?;
            writer.write(&format!(
                ", {})",
                spec_literal(codegen, &layout, FormatAlign::Right)?
            ));
        }
        (FormatSubject::Signed, FormatSpec::Layout(layout)) => {
            writer.write(&codegen.rt_helper(&FORMAT_SIGNED)?);
            writer.write("(int64(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                "), {})",
                spec_literal(codegen, &layout, FormatAlign::Right)?
            ));
        }
        (FormatSubject::Unsigned, FormatSpec::Layout(layout)) => {
            writer.write(&codegen.rt_helper(&FORMAT_INT)?);
            writer.write("(false, uint64(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                "), {})",
                spec_literal(codegen, &layout, FormatAlign::Right)?
            ));
        }
        (FormatSubject::Float, FormatSpec::Layout(layout)) => {
            let bits = if value.ty.is_some_and(|ty| {
                matches!(
                    codegen.types.get(ty),
                    Type::SizedNumeric(
                        Primitive::Float,
                        NumericWidth::F32 | NumericWidth::F16 | NumericWidth::BF16
                    )
                )
            }) {
                32
            } else {
                64
            };
            writer.write(&codegen.rt_helper(&FORMAT_FLOAT)?);
            writer.write("(float64(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                "), {bits}, {})",
                spec_literal(codegen, &layout, FormatAlign::Right)?
            ));
        }
        // D2.5/F4: a decimal formats its exact digits through the runtime
        // formatter; a precision rounds half to even.
        (FormatSubject::Decimal, FormatSpec::Layout(layout)) => {
            writer.write(&codegen.rt_helper(&FORMAT_DECIMAL)?);
            writer.write("(");
            super::decimal::write_dec(codegen, value, writer)?;
            writer.write(&format!(
                ", {})",
                spec_literal(codegen, &layout, FormatAlign::Right)?
            ));
        }
        (FormatSubject::Text, FormatSpec::Layout(layout)) => {
            writer.write(&codegen.rt_helper(&FORMAT_TEXT)?);
            writer.write("(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                ", {})",
                spec_literal(codegen, &layout, FormatAlign::Left)?
            ));
        }
        (FormatSubject::Instant, FormatSpec::Preset(preset)) => {
            let Some(ty) = value.ty else {
                return Err(format_error("instans operand has no type"));
            };
            let preset = match preset {
                InstansPreset::Iso => 'i',
                InstansPreset::Date => 'd',
                InstansPreset::Time => 't',
            };
            writer.write("func() string { __fmtValue := ");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                "; return {}(",
                codegen.rt_helper(&FORMAT_INSTANS)?
            ));
            generate_instans_format_expr("__fmtValue", ty, codegen, writer);
            writer.write(&format!(", {preset:?}) }}()"));
        }
        _ => return Err(format_error("operand type not admitted")),
    }
    Ok(())
}

#[cfg(test)]
#[path = "format_value_test.rs"]
mod tests;
