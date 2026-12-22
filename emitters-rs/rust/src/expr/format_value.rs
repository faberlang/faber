//! `value ¶ "spec"` expression emission for the Rust backend (D2.1).
//!
//! Each site calls one `faber::format` renderer with the spec decomposed into a
//! `faber::Fmt` literal; the spellings come from the `format` rows of the
//! runtime table. The spec was validated by typecheck; re-parsing here uses the
//! same shared parser, and a mismatch is a codegen error, never a guess.

use super::exact_int::helper;
use super::{CodegenError, ExprEmitter, HirExpression, Symbol};
use crate::scratch::Scratch;
use radix_codegen_shared::runtime_api::{
    DISPLAY_FRACTUS, FORMAT_DECIMAL, FORMAT_FLOAT, FORMAT_FMT, FORMAT_INSTANS, FORMAT_INT,
    FORMAT_MAGNUS, FORMAT_TEXT,
};
use radix_types::format_spec::{
    FormatAlign, FormatKind, FormatSpec, FormatSubject, InstansPreset, LayoutSpec, format_subject,
    parse_format_spec,
};

fn format_error(message: &str) -> CodegenError {
    CodegenError {
        message: format!("¶ format: {message}"),
        args: Vec::new(),
    }
}

fn spec_literal(spec: &LayoutSpec, default_align: FormatAlign) -> Result<String, CodegenError> {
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
        .map_or_else(|| "None".to_owned(), |p| format!("Some({p})"));
    Ok(format!(
        "{} {{ fill: {:?}, align: {align:?}, plus: {}, zero: {}, width: {}, precision: {precision}, kind: {kind:?} }}",
        helper(&FORMAT_FMT)?,
        spec.fill,
        spec.plus,
        spec.zero,
        spec.width.unwrap_or(0),
    ))
}

pub(super) fn generate_format_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    spec: Symbol,
) -> Result<(), CodegenError> {
    let parsed = parse_format_spec(emitter.codegen.resolve_symbol(spec))
        .map_err(|_| format_error("spec did not parse"))?;
    let subject = value.ty.map_or(FormatSubject::Unsupported, |ty| {
        format_subject(emitter.types, ty)
    });
    match (subject, parsed) {
        (FormatSubject::Signed, FormatSpec::Layout(layout))
            if super::big_integer_int::is_inf_expr(emitter, value) =>
        {
            emitter
                .writer
                .write(&format!("{}(", helper(&FORMAT_MAGNUS)?));
            super::big_integer_int::write_ref(emitter, value)?;
            emitter.writer.write(", ");
            emitter
                .writer
                .write(&spec_literal(&layout, FormatAlign::Right)?);
            emitter.writer.write(")");
        }
        (FormatSubject::Signed | FormatSubject::Unsigned, FormatSpec::Layout(layout)) => {
            emitter
                .writer
                .write(&format!("{}(i128::from(", helper(&FORMAT_INT)?));
            emitter.expr(value)?;
            emitter.writer.write("), ");
            emitter
                .writer
                .write(&spec_literal(&layout, FormatAlign::Right)?);
            emitter.writer.write(")");
        }
        (FormatSubject::Decimal, FormatSpec::Layout(layout)) => {
            emitter
                .writer
                .write(&format!("{}(", helper(&FORMAT_DECIMAL)?));
            super::decimal::write_dec(emitter, value)?;
            emitter.writer.write(", ");
            emitter
                .writer
                .write(&spec_literal(&layout, FormatAlign::Right)?);
            emitter.writer.write(")");
        }
        (FormatSubject::Float, FormatSpec::Layout(layout)) => {
            // The binding is typed: a bare float literal is otherwise an
            // ambiguous `{float}` and `.abs()` does not resolve.
            let rust_ty = value.ty.map_or_else(
                || "f64".to_owned(),
                |ty| crate::types::type_to_rust(emitter.codegen, ty, emitter.types),
            );
            let float = emitter.codegen.scratch(Scratch::Value);
            emitter
                .writer
                .write(&format!("{{ let {float}: {rust_ty} = "));
            emitter.expr(value)?;
            let widen = if rust_ty == "f64" {
                float.clone()
            } else {
                format!("f64::from({float})")
            };
            emitter.writer.write(&format!(
                "; {}({widen}, &{}({float}.abs()), ",
                helper(&FORMAT_FLOAT)?,
                helper(&DISPLAY_FRACTUS)?
            ));
            emitter
                .writer
                .write(&spec_literal(&layout, FormatAlign::Right)?);
            emitter.writer.write(") }");
        }
        (FormatSubject::Text, FormatSpec::Layout(layout)) => {
            emitter
                .writer
                .write(&format!("{}(&(", helper(&FORMAT_TEXT)?));
            emitter.expr(value)?;
            emitter.writer.write("), ");
            emitter
                .writer
                .write(&spec_literal(&layout, FormatAlign::Left)?);
            emitter.writer.write(")");
        }
        (FormatSubject::Instant, FormatSpec::Preset(preset)) => {
            let preset = match preset {
                InstansPreset::Iso => 'i',
                InstansPreset::Date => 'd',
                InstansPreset::Time => 't',
            };
            emitter
                .writer
                .write(&format!("{}((", helper(&FORMAT_INSTANS)?));
            emitter.expr(value)?;
            emitter
                .writer
                .write(&format!(").to_rfc3339(), {preset:?})"));
        }
        _ => return Err(format_error("operand type not admitted")),
    }
    Ok(())
}
