//! Literal, formatting, and console expression lowering for Go.
//!
//! This module owns expression forms that imply Go standard-library imports:
//! `fmt` for formatted strings, printing, and panic text; `os` for stderr
//! output. Import collection is handled by the wider Go backend, but the
//! expression choices here are the reason those imports may be required.
//!
//! TARGET CONTRACTS
//! ================
//! - `scriptum` uses `fmt.Sprintf`; each `§` placeholder becomes `%v`, and
//!   indexed placeholders become Go's one-based `%[n]v` form.
//! - Literal percent signs are escaped before reaching `fmt`.
//! - String literals decode the escapes the lexer keeps verbatim, then quote the
//!   text the Go way (`go_source_text_literal`).
//! - Regex literals build the `rt.RegexRegex` carrier of `faber/rt` through the
//!   failable `rt.RegexNew`; the generated pattern was validated by the
//!   compiler, so a failure is a loud panic at the literal. Patterns are
//!   emitted as quoted Go strings so source backticks cannot break the
//!   generated program.
//! - `nihil` lowers to Go `nil`.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    DEC_FMT, DEC_OF, DISPLAY_LIST, DISPLAY_VALOR, DISPLAY_VERUM, EXACT_STR, INF_S, INF_STR,
    REGEX_NEW, REGEX_REGEX,
};
use radix_hir::HirUnOp;
use radix_lexer::ascii_literal::decode_ascii_literal;
use radix_lexer::byte_literal::decode_hex_bytes;
use std::fmt::Write as _;

/// Go text for a non-finite float inside the display closures: `FormatFloat`
/// spells them `NaN`/`+Inf`/`-Inf`, and the `.0` suffix that marks a whole
/// float must never follow them. `inf`/`-inf` match the runner and Rust.
const FLOAT_NONFINITE_TEXT: &str = "if s == \"NaN\" { return s }; if s == \"+Inf\" { return \"inf\" }; if s == \"-Inf\" { return \"-inf\" };";

/// Opening text of a float display closure: `func(v <carrier>) string {..}(<carrier>(`.
/// A non-integral float prints its shortest digits (the shortest `'f'` form has
/// no `.` exactly when the value is integral). An integral `f64` prints the
/// exact decimal expansion with one fraction digit (`FormatFloat(v, 'f', 1)`),
/// matching the runner's `display_fractus` (`{:.1}`). An integral `f32` keeps
/// its shortest digits plus `.0`, matching the runner's `display_float_at_width`.
fn float_display_open(carrier: &str, bits: u8) -> String {
    let integral = if bits == 64 {
        "return strconv.FormatFloat(v, 'f', 1, 64)"
    } else {
        "return s + \".0\""
    };
    format!(
        "func(v {carrier}) string {{ s := strconv.FormatFloat(float64(v), 'f', -1, {bits}); {FLOAT_NONFINITE_TEXT} if !strings.Contains(s, \".\") {{ {integral} }}; return s }}({carrier}("
    )
}

pub(super) fn render_scriptum_template(template: &str, _arg_count: usize) -> String {
    // Go's `%v` continues after the last explicit `%[n]v`, but plain holes
    // count from 0 in their own order and ignore numbered holes. A template
    // that mixes the two therefore addresses its plain holes explicitly.
    let mixed = template_mixes_plain_and_numbered(template);
    let mut rendered = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    let mut plain_position = 0usize;
    while let Some(ch) = chars.next() {
        match ch {
            '%' => rendered.push_str("%%"),
            '§' => {
                let mut index = String::new();
                while chars.peek().is_some_and(char::is_ascii_digit) {
                    let Some(digit) = chars.next() else {
                        break;
                    };
                    index.push(digit);
                }
                if index.is_empty() {
                    if mixed {
                        write!(rendered, "%[{}]v", plain_position + 1).ok();
                    } else {
                        rendered.push_str("%v");
                    }
                    plain_position += 1;
                } else if let Ok(index) = index.parse::<usize>() {
                    write!(rendered, "%[{}]v", index + 1).ok();
                } else {
                    rendered.push_str("%!v(BADINDEX)");
                }
            }
            _ => rendered.push(ch),
        }
    }
    rendered
}

/// Whether `template` holds at least one plain `§` and one numbered `§N`.
fn template_mixes_plain_and_numbered(template: &str) -> bool {
    let (mut plain, mut numbered) = (false, false);
    let mut chars = template.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '§' {
            if chars.peek().is_some_and(char::is_ascii_digit) {
                numbered = true;
            } else {
                plain = true;
            }
        }
    }
    plain && numbered
}
pub(super) fn generate_display_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(elem_ty) = direct_generator_call_yield_ty(codegen, arg) {
        generate_array_display_expr(codegen, arg, elem_ty, writer)?;
        return Ok(());
    }
    // An exact integer operation is not a store: its value may lie past its
    // own type (`i64::MAX + 1` is 2^63) and prints as the exact value.
    if super::reduction::wide_product_tree(codegen, arg) {
        writer.write(&codegen.rt_helper(&INF_STR)?);
        writer.write("(");
        super::inf::write_operand(codegen, arg, writer)?;
        writer.write(")");
        return Ok(());
    }
    if super::exact::is_exact_node(codegen, arg) {
        // A strict `+ - ×` tree over wrapping words keeps its exact value past
        // the 64-bit exact carrier (ruling 17a's runner exception): the
        // unbounded `inf` arithmetic builds it and the display reads it whole.
        if super::exact::wide_origin_tree(codegen, arg) {
            writer.write(&codegen.rt_helper(&INF_STR)?);
            writer.write("(");
            super::inf::write_operand(codegen, arg, writer)?;
            writer.write(")");
            return Ok(());
        }
        writer.write(&codegen.rt_helper(&EXACT_STR)?);
        writer.write("(");
        super::exact::generate_exact_operand(codegen, arg, writer)?;
        writer.write(")");
        return Ok(());
    }
    // An `optional` parameter keeps pointer storage (`*T`) under its core type
    // `T` (also inside a null-check-narrowed block): render it as an optional,
    // the value when present and `nihil` when absent, like the runner.
    if super::narrowed_use_requires_unwrap(codegen, arg)
        && let Some(ty) = arg.ty
    {
        return generate_option_display_expr(codegen, arg, ty, writer);
    }
    display_by_receiver_type(codegen, arg, writer)
}

fn display_by_receiver_type(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_byte_buffer_element_expr(codegen, arg) {
        let mut value = CodeWriter::new();
        generate_expr(codegen, arg, &mut value)?;
        writer.write(&types::bits_hex_display(
            &value.finish(),
            radix_types::BitsWidth::B8,
        ));
        return Ok(());
    }
    match arg
        .ty
        .map(|ty| display_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Bool)) => {
            generate_bool_display_from_expr(codegen, arg, writer)?;
        }
        Some(ty) if types::half_bits_field(ty).is_some() => {
            return Err(types::unsupported_half_operation());
        }
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)) => {
            generate_fractus_display_from_expr(codegen, arg, writer)?;
        }
        Some(Type::Primitive(Primitive::None)) => {
            generate_nihil_display_from_expr(codegen, arg, writer)?;
        }
        // A raw-bits value prints as hex at its full width.
        Some(Type::Bits(width)) => {
            let mut value = CodeWriter::new();
            generate_expr(codegen, arg, &mut value)?;
            writer.write(&types::bits_hex_display(&value.finish(), *width));
        }
        // D2.6: a decimal displays in its shortest form; an unstored
        // computation shows its exact value.
        Some(Type::Primitive(Primitive::Decimal)) => {
            super::decimal::write_display(codegen, arg, writer)?;
        }
        Some(Type::SizedNumeric(Primitive::Int, width)) if width.is_decimal() => {
            super::decimal::write_display(codegen, arg, writer)?;
        }
        // A range prints as its construction literal: bounds, glyph and any
        // step (`2‥5`, `2…5`, `0…9 per 3`).
        Some(Type::Range(bound, _)) => {
            generate_expr(codegen, arg, writer)?;
            write_range_format(codegen, *bound, writer)?;
        }
        Some(Type::Option(inner_ty)) => {
            generate_option_display_expr(codegen, arg, *inner_ty, writer)?;
        }
        Some(
            Type::Array(elem_ty)
            | Type::RangedArray {
                element: elem_ty, ..
            }
            | Type::BoundedArray {
                element: elem_ty, ..
            }
            | Type::Queue(elem_ty)
            | Type::Stack(elem_ty)
            | Type::BoundedQueue {
                element: elem_ty, ..
            }
            | Type::BoundedStack {
                element: elem_ty, ..
            },
        ) => {
            generate_array_display_expr(codegen, arg, *elem_ty, writer)?;
        }
        Some(Type::Map(key_ty, value_ty)) => {
            generate_map_display_expr(codegen, arg, *key_ty, *value_ty, writer)?;
        }
        // A set prints in list shape, `[a, b]`, through `rt.SetDisplay`.
        Some(Type::Set(elem_ty)) => {
            let mut set = CodeWriter::new();
            generate_expr(codegen, arg, &mut set)?;
            writer.write(&super::show::set_display(codegen, &set.finish(), *elem_ty)?);
        }
        // A tensor or vector prints as its flat element list, like the other
        // targets. A matrix keeps its two-dimensional row-major shell.
        Some(Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _) | Type::Record(_)) => {
            let mut value = CodeWriter::new();
            generate_expr(codegen, arg, &mut value)?;
            if let Some(ty) = arg.ty {
                writer.write(&super::show::show_member(
                    codegen,
                    &value.finish(),
                    ty,
                    false,
                )?);
            }
        }
        Some(Type::BoundedBytes { .. }) => {
            let mut value = CodeWriter::new();
            generate_expr(codegen, arg, &mut value)?;
            writer.write(&format!(
                "{}({}, func(item byte) string {{ return {} }})",
                codegen.rt_helper(&DISPLAY_LIST)?,
                value.finish(),
                types::bits_hex_display("item", radix_types::BitsWidth::B8),
            ));
        }
        // B2: a tuple prints `iuncta [a, b]` with each part at its declared
        // type.
        Some(Type::Tuple(parts)) => {
            let mut value = CodeWriter::new();
            generate_expr(codegen, arg, &mut value)?;
            writer.write(&super::show::tuple_display(
                codegen,
                &value.finish(),
                parts,
            )?);
        }
        // D2.8: a genus or discretio prints its construction literal through
        // the file's `faberShow<Name>` helper.
        Some(Type::Struct(_) | Type::Enum(_) | Type::Applied(_, _))
            if show_helper_call(codegen, arg.ty).is_some() =>
        {
            writer.write(&show_helper_call(codegen, arg.ty).unwrap_or_default());
            writer.write("(");
            generate_expr(codegen, arg, writer)?;
            writer.write(")");
        }
        // S5: value and json display through the dynamic display.value
        // renderer so boxed scalars, byte buffers, collections, genus records,
        // and tensor/vector carriers render with Faber display semantics.
        Some(Type::Primitive(Primitive::Value | Primitive::Json)) => {
            let (callee, extra) = codegen.display_call(&DISPLAY_VALOR)?;
            writer.write(&callee);
            writer.write("(");
            generate_expr(codegen, arg, writer)?;
            writer.write(&extra);
            writer.write(")");
        }
        _ => generate_expr(codegen, arg, writer)?,
    }
    Ok(())
}

/// Whether `arg` directly indexes one byte from a `list<b8, [N]>` or `bytes`
/// buffer. Type checking types those element reads as `u8`, while the reference
/// runner displays them as two-digit lowercase hex in `§` templates. Range slices
/// return a byte buffer rather than `u8`, and explicit `u8` bindings keep decimal.
fn is_byte_buffer_element_expr(codegen: &GoCodegen<'_>, arg: &HirExpression) -> bool {
    let mut inner = arg;
    while let HirExpressionKind::Marked { expr, .. } = &inner.kind {
        inner = expr.as_ref();
    }
    let HirExpressionKind::Index(object, _) = &inner.kind else {
        return false;
    };
    if !matches!(
        inner
            .ty
            .or(arg.ty)
            .map(|ty| display_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::SizedNumeric(
            Primitive::Int,
            radix_types::NumericWidth::U8
        ))
    ) {
        return false;
    }
    let mut object = object.as_ref();
    while let HirExpressionKind::Marked { expr, .. } = &object.kind {
        object = expr.as_ref();
    }
    object.ty.is_some_and(|ty| {
        matches!(
            display_receiver_type(codegen.types.get(ty), codegen.types),
            Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes)
        )
    })
}

/// The `faberShow<Name>` helper a display of `ty` calls (D2.8), if any.
fn show_helper_call(codegen: &GoCodegen<'_>, ty: Option<radix_types::TypeId>) -> Option<String> {
    let def = super::show::show_def_of_type(codegen, ty?)?;
    super::show::show_call_name(codegen, def)
}

fn direct_generator_call_yield_ty(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
) -> Option<radix_types::TypeId> {
    let HirExpressionKind::Call(callee, _, _, _) = &arg.kind else {
        return None;
    };
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return None;
    };
    codegen.generator_yield_ty(def_id)
}

fn generate_bool_display_from_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // S5: bivalens display routes through the module's display.verum renderer.
    let (callee, extra) = codegen.display_call(&DISPLAY_VERUM)?;
    writer.write(&callee);
    writer.write("(");
    super::ops::generate_bare_operand(codegen, arg, writer)?;
    writer.write(&extra);
    writer.write(")");
    Ok(())
}

fn generate_fractus_display_from_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // An `f32` prints at its own precision (`1 ÷ 3` is 0.33333334, not the
    // float64 expansion of the nearest single).
    let is_f32 = matches!(
        arg.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::SizedNumeric(
            Primitive::Float,
            radix_types::NumericWidth::F32
        ))
    );
    let (bits, carrier) = if is_f32 {
        (32, "float32")
    } else {
        (64, "float64")
    };
    writer.write(&float_display_open(carrier, bits));
    generate_expr(codegen, arg, writer)?;
    writer.write("))");
    Ok(())
}

fn generate_nihil_display_from_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() string { _ = any(");
    generate_expr(codegen, arg, writer)?;
    writer.write(&format!("); return {} }}()", codegen.none_literal()));
    Ok(())
}

fn generate_option_display_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    inner_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() string { v := ");
    generate_expr(codegen, arg, writer)?;
    writer.write(&format!(
        "; if v == nil {{ return {} }}; return ",
        codegen.none_literal()
    ));
    generate_display_from_go_value(
        &super::show::option_payload(codegen, "v", inner_ty),
        inner_ty,
        codegen,
        writer,
    )?;
    writer.write(" }()");
    Ok(())
}

fn generate_array_display_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    elem_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // S5: the `'[' + strings.Join(parts, ", ") + ']'` shell lives in the
    // faber/rt module as display.list; the type-aware element renderer stays
    // at the call site as a closure so per-element display semantics are
    // unchanged.
    let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
    writer.write(&codegen.rt_helper(&DISPLAY_LIST)?);
    writer.write("(");
    generate_expr(codegen, arg, writer)?;
    writer.write(", func(item ");
    writer.write(&elem_go_ty);
    writer.write(") string { return ");
    writer.write(&super::show::show_member(codegen, "item", elem_ty, false)?);
    writer.write(" })");
    Ok(())
}

fn generate_map_display_expr(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    key_ty: radix_types::TypeId,
    value_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut map = CodeWriter::new();
    generate_expr(codegen, arg, &mut map)?;
    writer.write(&super::show::map_display(
        codegen,
        &map.finish(),
        key_ty,
        value_ty,
    )?);
    Ok(())
}

pub(super) fn generate_display_from_go_value(
    value_expr: &str,
    ty: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match display_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Primitive(Primitive::Bool) => {
            // S5: bivalens display routes through the module's display.verum
            // renderer.
            let (callee, extra) = codegen.display_call(&DISPLAY_VERUM)?;
            writer.write(&callee);
            writer.write("(");
            writer.write(value_expr);
            writer.write(&extra);
            writer.write(")");
        }
        Type::Primitive(Primitive::String) => writer.write(value_expr),
        // A range prints as its construction literal, bounds and glyph
        // (`2‥5` exclusive, `2…5` inclusive, `0…9 per 3` stepped).
        Type::Range(bound, _) => {
            writer.write(value_expr);
            write_range_format(codegen, *bound, writer)?;
        }
        // An `f32` member prints at its own precision, like a bare `f32`.
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => {
            generate_f32_display_from_go_value(value_expr, writer);
        }
        ty if types::half_bits_field(ty).is_some() => {
            return Err(types::unsupported_half_operation());
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            generate_fractus_display_from_go_value(value_expr, writer);
        }
        Type::Primitive(Primitive::None) => writer.write(&codegen.none_literal()),
        Type::Bits(width) => writer.write(&types::bits_hex_display(value_expr, *width)),
        Type::BoundedBytes { .. } => {
            writer.write(&format!(
                "{}({}, func(item byte) string {{ return {} }})",
                codegen.rt_helper(&DISPLAY_LIST)?,
                value_expr,
                types::bits_hex_display("item", radix_types::BitsWidth::B8),
            ));
        }
        // A collection payload (`list<b8> ∪ nihil`) shows element by element
        // through the composite shell; Go's `%v` would print raw integers.
        Type::Array(_)
        | Type::RangedArray { .. }
        | Type::BoundedArray { .. }
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. }
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Map(_, _)
        | Type::Set(_)
        | Type::Tuple(_)
        | Type::Record(_) => {
            writer.write(&super::show::show_member(codegen, value_expr, ty, false)?);
        }
        Type::Struct(_) | Type::Enum(_) | Type::Applied(_, _)
            if show_helper_call(codegen, Some(ty)).is_some() =>
        {
            writer.write(&show_helper_call(codegen, Some(ty)).unwrap_or_default());
            writer.write("(");
            writer.write(value_expr);
            writer.write(")");
        }
        Type::Primitive(Primitive::Decimal) => {
            writer.write(&codegen.rt_helper(&DEC_FMT)?);
            writer.write("(");
            writer.write(&codegen.rt_helper(&DEC_OF)?);
            writer.write("(int64(");
            writer.write(value_expr);
            writer.write(")))");
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            writer.write(&codegen.rt_helper(&DEC_FMT)?);
            writer.write("(");
            writer.write(&codegen.rt_helper(&DEC_OF)?);
            writer.write("(int64(");
            writer.write(value_expr);
            writer.write(")))");
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            generate_instans_format_expr(value_expr, ty, codegen, writer);
        }
        // S5: nested value/json elements inside a collection render through the
        // dynamic display.value renderer.
        Type::Primitive(Primitive::Value | Primitive::Json) => {
            let (callee, extra) = codegen.display_call(&DISPLAY_VALOR)?;
            writer.write(&callee);
            writer.write("(");
            writer.write(value_expr);
            writer.write(&extra);
            writer.write(")");
        }
        _ => {
            writer.write("fmt.Sprint(");
            writer.write(value_expr);
            writer.write(")");
        }
    }
    Ok(())
}

fn write_range_format(
    codegen: &GoCodegen<'_>,
    bound: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let scale = match display_receiver_type(codegen.types.get(bound), codegen.types) {
        Type::Primitive(Primitive::Decimal) => Some(8),
        Type::SizedNumeric(Primitive::Int, width) => width.decimal_scale(),
        _ => None,
    };
    if let Some(scale) = scale {
        writer.write(".Forma(func(v ");
        writer.write(&types::type_to_go(codegen, bound)?);
        writer.write(") string { return ");
        writer.write(&codegen.rt_helper(&DEC_FMT)?);
        writer.write("(");
        writer.write(&codegen.rt_helper(&DEC_OF)?);
        writer.write(&format!("(int64(v), {scale}))"));
        writer.write(" })");
    } else {
        writer.write(".Forma()");
    }
    Ok(())
}

fn generate_f32_display_from_go_value(value_expr: &str, writer: &mut CodeWriter) {
    writer.write(&float_display_open("float32", 32));
    writer.write(value_expr);
    writer.write("))");
}

fn generate_fractus_display_from_go_value(value_expr: &str, writer: &mut CodeWriter) {
    writer.write(&float_display_open("float64", 64));
    writer.write(value_expr);
    writer.write("))");
}

pub(super) fn generate_scriptum_expr(
    codegen: &GoCodegen<'_>,
    template: radix_lexer::Symbol,
    args: &[HirExpression],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("fmt.Sprintf(");
    writer.write(&go_source_text_literal(&render_scriptum_template(
        codegen.resolve_symbol(template),
        args.len(),
    )));
    for arg in args {
        writer.write(", ");
        generate_display_expr(codegen, arg, writer)?;
    }
    writer.write(")");
    Ok(())
}

pub(super) fn generate_panic_expr(
    codegen: &GoCodegen<'_>,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The runner turns a `panic` (and `mori`, which lowers to the same HIR)
    // into the explicit program abort: the `abort: <text>` line, never a
    // native Go panic. GC-001 U3: literal panic text panics directly without
    // a fmt.Sprint round-trip.
    if let Some(lit) = string_literal_text(codegen, value) {
        writer.write(&crate::trap_form::abort_raw(codegen, &lit));
        return Ok(());
    }
    codegen.note_trap_family();
    writer.write("panic(rt.TrapAbort(fmt.Sprint(");
    generate_expr(codegen, value, writer)?;
    writer.write(")))");
    Ok(())
}

pub(crate) fn generate_literal(
    codegen: &GoCodegen<'_>,
    literal: &HirLiteral,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match literal {
        HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => writer.write(&v.to_string()),
        // A literal beyond `u64` can only type as `inf` (ruling 34): a
        // `*big.Int` built from its decimal digits.
        HirLiteral::BigInt(text) => writer.write(&format!(
            "{}({:?})",
            codegen.rt_helper(&INF_S)?,
            text.as_ref()
        )),
        HirLiteral::Infinity => writer.write(&go_float_literal(f64::INFINITY)),
        HirLiteral::NaN => writer.write(&go_float_literal(f64::NAN)),
        // decimal-widths D1: text-carrying decimals emit via the f64 path.
        HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => {
            writer.write(&go_float_literal(*v));
        }
        HirLiteral::String(sym) => {
            writer.write(&go_source_text_literal(codegen.resolve_symbol(*sym)));
        }
        HirLiteral::Regex(pattern, flags) => {
            let trap = crate::trap_form::conversion_fail_raw(codegen, "err.Error()");
            writer.write(&format!(
                "func() {} {{ v, err := {}({}); if err != nil {{ {trap} }}; return v }}()",
                codegen.rt_helper(&REGEX_REGEX)?,
                codegen.rt_helper(&REGEX_NEW)?,
                render_regex_pattern(
                    codegen.resolve_symbol(*pattern),
                    flags.map(|flags| codegen.resolve_symbol(flags)),
                ),
            ));
        }
        HirLiteral::Bool(v) => writer.write(if *v { "true" } else { "false" }),
        HirLiteral::Ascii(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            let decoded = decode_ascii_literal(raw).map_err(|err| CodegenError {
                message: format!("invalid ascii literal reached Go codegen: {err:?}"),
                args: Vec::new(),
            })?;
            writer.write(&format!("{decoded:?}"));
        }
        HirLiteral::Bytes(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            let bytes = decode_hex_bytes(raw).map_err(|err| CodegenError {
                message: format!("invalid list<b8> literal reached Go codegen: {err:?}"),
                args: Vec::new(),
            })?;
            generate_octeti_literal(&bytes, writer);
        }
        HirLiteral::JsonValue(value) => generate_json_valor_literal(codegen, value, writer),
        HirLiteral::Nil => writer.write("nil"),
    }
    Ok(())
}

/// The Go string literal for Faber source text `raw`: the lexer keeps a
/// literal's escapes (`\\`, `\n`, ...) verbatim, so they are decoded first and
/// the decoded text is quoted the Go way (never Rust's `{:?}`, which writes a
/// backslash as two and a combining mark as `\u{..}`).
pub(crate) fn go_source_text_literal(raw: &str) -> String {
    go_quote(&radix_codegen_shared::text_literal::unescape_faber_text(
        raw,
    ))
}

/// Quote an already-decoded text value as a Go string literal.
pub(crate) fn go_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\'' => out.push('\''),
            c if c.escape_debug().count() == 1 => out.push(c),
            c if u32::from(c) <= 0xFFFF => {
                write!(out, "\\u{:04x}", u32::from(c)).ok();
            }
            c => {
                write!(out, "\\U{:08x}", u32::from(c)).ok();
            }
        }
    }
    out.push('"');
    out
}

pub(crate) fn render_regex_pattern(pattern: &str, flags: Option<&str>) -> String {
    let pattern = match flags {
        Some(flags) if !flags.is_empty() => format!("(?{flags}){pattern}"),
        _ => pattern.to_owned(),
    };
    go_quote(&pattern)
}

fn generate_octeti_literal(bytes: &[u8], writer: &mut CodeWriter) {
    writer.write("[]byte{");
    for (index, byte) in bytes.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(&format!("0x{byte:02x}"));
    }
    writer.write("}");
}

fn generate_json_valor_literal(
    codegen: &GoCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) {
    use radix_syntax::JsonValue;

    match value {
        JsonValue::Object(members) => {
            writer.write("map[string]any{");
            for (index, member) in members.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                writer.write(&go_source_text_literal(codegen.resolve_symbol(member.key)));
                writer.write(": ");
                generate_json_valor_literal(codegen, &member.value, writer);
            }
            writer.write("}");
        }
        JsonValue::Array(elements) => {
            writer.write("[]any{");
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                generate_json_valor_literal(codegen, element, writer);
            }
            writer.write("}");
        }
        JsonValue::String(sym) => {
            writer.write(&go_source_text_literal(codegen.resolve_symbol(*sym)));
        }
        JsonValue::Int(value) => writer.write(&value.to_string()),
        JsonValue::Float(value) => writer.write(&go_float_literal(*value)),
        JsonValue::Bool(value) => writer.write(if *value { "true" } else { "false" }),
        JsonValue::Null => writer.write("nil"),
    }
}

pub(super) fn generate_json_valor_for_go_type(
    codegen: &GoCodegen<'_>,
    value: &radix_syntax::JsonValue,
    expected_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_syntax::JsonValue;

    match (
        value,
        normalize_receiver_type(codegen.types.get(expected_ty), codegen.types),
    ) {
        (JsonValue::Object(members), Type::Map(key_ty, value_ty)) => {
            writer.write("map[");
            writer.write(&types::type_to_go(codegen, *key_ty)?);
            writer.write("]");
            writer.write(&types::type_to_go(codegen, *value_ty)?);
            writer.write("{");
            for (index, member) in members.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                generate_json_object_key_for_go_type(codegen, member.key, *key_ty, writer)?;
                writer.write(": ");
                generate_json_valor_for_go_type(codegen, &member.value, *value_ty, writer)?;
            }
            writer.write("}");
        }
        (JsonValue::Array(elements), Type::Array(elem_ty)) => {
            writer.write("[]");
            writer.write(&types::type_to_go(codegen, *elem_ty)?);
            writer.write("{");
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                generate_json_valor_for_go_type(codegen, element, *elem_ty, writer)?;
            }
            writer.write("}");
        }
        (
            JsonValue::String(sym),
            Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Regex),
        ) => {
            writer.write(&go_source_text_literal(codegen.resolve_symbol(*sym)));
        }
        (JsonValue::Int(value), Type::Primitive(Primitive::Int)) => {
            writer.write(&value.to_string());
        }
        (JsonValue::Int(value), Type::Primitive(Primitive::Float)) => {
            #[allow(clippy::cast_precision_loss)]
            writer.write(&go_float_literal(*value as f64));
        }
        (JsonValue::Float(value), Type::Primitive(Primitive::Float)) => {
            writer.write(&go_float_literal(*value));
        }
        (JsonValue::Bool(value), Type::Primitive(Primitive::Bool)) => {
            writer.write(if *value { "true" } else { "false" });
        }
        (JsonValue::Null, Type::Option(_) | Type::Primitive(Primitive::None)) => {
            writer.write("nil");
        }
        // need 3c8c1cb4: a `T ∪ none` slot is a Go `*T`; a non-null member is
        // materialized into a fresh variable whose address is stored, the same
        // shape every other plain-T-into-optional site emits. Nested options
        // collapse to the one pointer, as `type_to_go` does.
        (_, Type::Option(inner)) => {
            let mut innermost = *inner;
            while let Type::Option(next) = codegen.types.get(innermost) {
                innermost = *next;
            }
            // An optional genus is the genus pointer itself: no box.
            if types::is_genus_pointer(codegen, innermost) {
                return generate_json_valor_for_go_type(codegen, value, innermost, writer);
            }
            writer.write("func() *");
            writer.write(&types::type_to_go(codegen, innermost)?);
            writer.write(" { v := ");
            generate_json_valor_for_go_type(codegen, value, innermost, writer)?;
            writer.write("; return &v }()");
        }
        (_, Type::Primitive(Primitive::Value | Primitive::Unknown)) => {
            generate_json_valor_literal(codegen, value, writer);
        }
        _ => {
            return Err(CodegenError::not_yet(
                "JSON valor literal cannot be emitted for requested Go target type".to_owned(),
                Vec::new(),
            ));
        }
    }
    Ok(())
}

fn generate_json_object_key_for_go_type(
    codegen: &GoCodegen<'_>,
    key: radix_lexer::Symbol,
    key_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(key_ty), codegen.types) {
        Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Regex) => {
            writer.write(&go_source_text_literal(codegen.resolve_symbol(key)));
            Ok(())
        }
        _ => Err(CodegenError {
            message: "JSON object keys only lower to text-like Go map keys".to_owned(),
            args: Vec::new(),
        }),
    }
}

/// Go text for IEEE `-0.0`. A Go constant has no negative zero: `-0.0` and
/// `float64(-0.0)` fold to `+0`, so the sign must come from a call.
pub(super) const GO_NEGATIVE_ZERO: &str = "math.Copysign(0, -1)";

const NEGATIVE_ZERO_BITS: u64 = 1 << 63;

fn float_literal_value(expr: &HirExpression) -> Option<f64> {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(*value),
        _ => None,
    }
}

/// A positive-zero float literal: the operand of a source `-0.0`, which Go
/// would constant-fold to `+0`.
pub(super) fn is_positive_zero_literal(expr: &HirExpression) -> bool {
    float_literal_value(expr).is_some_and(|value| value.to_bits() == 0)
}

/// Whether `expr` is emitted through [`GO_NEGATIVE_ZERO`] (and so needs `math`):
/// a `-0.0` source literal, however the front end spelled it.
pub(crate) fn spells_negative_zero(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => is_positive_zero_literal(operand),
        _ => float_literal_value(expr).is_some_and(|value| value.to_bits() == NEGATIVE_ZERO_BITS),
    }
}

/// Whether a folded float value's Go spelling is a `math` call: NaN,
/// ±infinity and `-0.0` print as `math.NaN()`, `math.Inf(±1)` and
/// `math.Copysign(0, -1)` (see [`go_float_literal`]).
pub(crate) fn go_float_literal_needs_math(value: f64) -> bool {
    !value.is_finite() || value.to_bits() == NEGATIVE_ZERO_BITS
}

pub(crate) fn go_float_literal(value: f64) -> String {
    if value.is_nan() {
        "math.NaN()".to_owned()
    } else if value.to_bits() == NEGATIVE_ZERO_BITS {
        GO_NEGATIVE_ZERO.to_owned()
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            "math.Inf(-1)".to_owned()
        } else {
            "math.Inf(1)".to_owned()
        }
    } else {
        let rendered = value.to_string();
        if !rendered.contains('.') && !rendered.contains('e') && !rendered.contains('E') {
            format!("{rendered}.0")
        } else {
            rendered
        }
    }
}

/// The decimal literal text and width for a literal expression, if its target
/// type is decimal (decimal-widths D5).
pub(super) fn decimal_literal_payload(
    expr: &radix_hir::HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<(radix_lexer::Symbol, radix_types::NumericWidth)> {
    radix_codegen_shared::decimal::decimal_literal_payload(expr, codegen.types)
}

/// Whether `expr` is a written integer constant that lands in a decimal slot:
/// the literal has no fraction digits of its own, but its type is decimal. It
/// joins by exact value, so the carrier needs the width's scale.
pub(super) fn decimal_int_literal_payload(
    expr: &radix_hir::HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<(u64, radix_types::NumericWidth)> {
    let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) = &expr.kind
    else {
        return None;
    };
    let width = radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types)?;
    Some((*value, width))
}

/// Emit a written integer constant in a decimal slot as its scaled carrier
/// constant: `5` in a `d64` slot is `500000000`, so it stores and prints `5`.
pub(super) fn generate_decimal_int_literal_go(
    value: u64,
    width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let scale = radix_codegen_shared::decimal::decimal_scale_factor(width);
    let carrier = scale
        .and_then(|scale| i128::from(value).checked_mul(scale))
        .and_then(|carrier| i64::try_from(carrier).ok());
    let Some(carrier) = carrier else {
        return Err(CodegenError {
            message: "decimal literal carrier is outside the declared width".to_owned(),
            args: Vec::new(),
        });
    };
    writer.write(&carrier.to_string());
    Ok(())
}

/// Emit a decimal-typed literal as the scaled carrier constant (`int64` for
/// d64).
pub(super) fn generate_decimal_literal_go(
    codegen: &GoCodegen<'_>,
    text: radix_lexer::Symbol,
    width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let text = codegen.resolve_symbol(text);
    let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(text, width) else {
        return Err(CodegenError {
            message: "decimal literal carrier is outside the declared width".to_owned(),
            args: Vec::new(),
        });
    };
    // Go integer literals are untyped; the carrier type comes from context
    // (the wrapping type-directed cast).
    writer.write(&carrier.to_string());
    Ok(())
}
