//! HIR → Rust scalar conversion emission.
//!
//! Owns `parse`, `from_str_radix`, `try_from`, `utf8`, regex, intervallum, and
//! sermo materialization codegen. Each function emits Rust source for a
//! specific scalar conversion pattern with recovery/propagation policy.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Owned-arg signatures are the emitter contract.
#![allow(clippy::match_same_arms, clippy::needless_pass_by_value)]
use super::{
    CodegenError, ExprEmitter, FailureCarrier, HirExpression, HirExpressionKind, HirLiteral,
    Primitive, ReceiverMark, ResultAbort, RustCodegen, Symbol, Type, TypeId, apply_regex_flags,
    begin_handled_conversion_match, conversion_aborts, conversion_propagates, type_from_id,
    type_to_rust, wrap_ok, wrap_some, write_closed_result_conversion_outcome,
    write_handled_match_suffix, write_option_conversion_outcome, write_parse_conversion_outcome,
    write_recovery_fallback, write_recovery_value_as, write_result_conversion_outcome_at,
    write_rust_string_literal,
};
use crate::runtime_spelling::runtime_helper;
use radix_codegen_shared::hints;
use radix_codegen_shared::runtime_api::REGEX_COMPILE_OR_TRAP;
use radix_types::{DefId, TypeTable};

pub(super) use radix_codegen_shared::hints::EndianHint;

pub(super) fn radix_hint(codegen: &RustCodegen<'_>, params: &[Symbol]) -> Option<u32> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "hex" => Some(16),
            "bin" => Some(2),
            "oct" => Some(8),
            _ => None,
        })
}

pub(super) fn endian_hint(codegen: &RustCodegen<'_>, params: &[Symbol]) -> Option<EndianHint> {
    hints::endian_hint(params, |param| {
        hints::classify(codegen.resolve_symbol(*param))
    })
}

pub(super) fn endian_width_rust_type(width: radix_types::NumericWidth) -> Option<&'static str> {
    match width {
        radix_types::NumericWidth::I16 => Some("i16"),
        radix_types::NumericWidth::I32 => Some("i32"),
        radix_types::NumericWidth::I64 => Some("i64"),
        radix_types::NumericWidth::U16 => Some("u16"),
        radix_types::NumericWidth::U32 => Some("u32"),
        radix_types::NumericWidth::U64 => Some("u64"),
        radix_types::NumericWidth::F32 => Some("f32"),
        radix_types::NumericWidth::F64 => Some("f64"),
        _ => None,
    }
}

/// Whether a sized numeric width has a Rust scalar byte row: a native
/// `from_*_bytes` width, or a half float decoded through its bit codec.
pub(super) fn endian_scalar_codec(width: radix_types::NumericWidth) -> bool {
    endian_width_rust_type(width).is_some()
        || super::bytes_tensor::half_codec(&Type::SizedNumeric(Primitive::Float, width)).is_some()
}

/// Prefer a literal pack width. Finalize rewrites conversion `expr.ty` to the
/// inferred `ascii<N>`; `HirConversionTarget` can still name the surface hole.
/// Named `format!` width is an expression, so `_` is not valid Rust.
fn materialized_ascii_pack_capacity(
    target_capacity: radix_types::IndexId,
    result_ty: Option<TypeId>,
    types: &radix_types::TypeTable,
) -> radix_types::IndexId {
    if matches!(
        types.get_index(target_capacity),
        radix_types::IndexExpr::Literal(_)
    ) {
        return target_capacity;
    }
    if let Some(ty) = result_ty
        && let Type::BoundedAscii { capacity } = types.get(ty)
        && matches!(
            types.get_index(*capacity),
            radix_types::IndexExpr::Literal(_)
        )
    {
        return *capacity;
    }
    target_capacity
}

pub(super) fn generate_ascii_format_pack_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    capacity: radix_types::IndexId,
    result_ty: Option<TypeId>,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Some(radix) = radix_hint(emitter.codegen, params) else {
        return Err(CodegenError {
            message: "ascii format pack requires Hex, Bin, or Oct".to_owned(),
            args: Vec::new(),
        });
    };
    let spec = match radix {
        16 => "x",
        2 => "b",
        8 => "o",
        _ => {
            return Err(CodegenError {
                message: "ascii format pack requires Hex, Bin, or Oct".to_owned(),
                args: Vec::new(),
            });
        }
    };
    let capacity = materialized_ascii_pack_capacity(capacity, result_ty, emitter.types);
    let width = crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
    let tmp = emitter.codegen.temp_name('t', source.id.0);
    if super::super::big_integer_int::is_inf_expr(emitter, source) {
        // `inf` packs its digits (zero-padded to the capacity); a negative
        // value or one wider than the capacity fails.
        let radix = match radix {
            16 => "faber::Radix::Hex",
            2 => "faber::Radix::Bin",
            _ => "faber::Radix::Oct",
        };
        let mark = begin_handled_conversion_match(emitter, recovery);
        emitter.writer.write("{ let ");
        emitter.writer.write(&tmp);
        emitter.writer.write(" = ");
        super::super::big_integer_int::write_ref(emitter, source)?;
        let pack = super::super::exact_int::helper(&radix_codegen_shared::runtime_api::INF_PACK)?;
        emitter.writer.write(&format!(
            "; if {tmp}.is_negative() {{ Err(\"ascii packing cannot use a negative source\") }} else {{ faber::AsciiN::<{width}>::try_from_ascii(&faber::Ascii::new(&{pack}({tmp}, {radix}, {width}))).map_err(|_| \"ascii packing exceeds the available width\") }} }}"
        ));
        return write_result_conversion_outcome_at(
            emitter,
            mark,
            recovery,
            "ascii packing exceeds the available width",
            ResultAbort::OkStatic,
        );
    }
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("{ let ");
    emitter.writer.write(&tmp);
    emitter.writer.write(" = ");
    emitter.expr(source)?;
    emitter.writer.write("; if (");
    emitter.writer.write(&tmp);
    emitter
        .writer
        .write(" as i128) < 0 { Err(\"ascii packing cannot use a negative source\") } else { faber::AsciiN::<");
    emitter.writer.write(&width);
    emitter
        .writer
        .write(">::try_from_ascii(&faber::Ascii::new(&format!(\"{:0width$");
    emitter.writer.write(spec);
    emitter.writer.write("}\", ");
    emitter.writer.write(&tmp);
    emitter.writer.write(", width = ");
    emitter.writer.write(&width);
    emitter
        .writer
        .write("))).map_err(|_| \"ascii packing exceeds the available width\") } }");
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        "ascii packing exceeds the available width",
        ResultAbort::OkStatic,
    )
}

pub(super) fn generate_bytes_endian_number_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: radix_types::NumericWidth,
    bounded_source: bool,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(CodegenError {
            message: "list<b8> endian conversio requires Be or Le".to_owned(),
            args: Vec::new(),
        });
    };
    // A half float has no native `from_*_bytes`: its two bytes read as the
    // `u16` half pattern through the runtime bit codec into the `f32` carrier.
    let half = super::bytes_tensor::half_codec(&Type::SizedNumeric(Primitive::Float, width));
    let Some(rust_ty) = endian_width_rust_type(width) else {
        if half.is_none() {
            return Err(CodegenError {
                message: "list<b8> endian conversio requires i16/i32/i64/u16/u32/u64".to_owned(),
                args: Vec::new(),
            });
        }
        return generate_bytes_endian_half_expr(
            emitter,
            source,
            width,
            bounded_source,
            params,
            recovery,
        );
    };
    let from = match hint {
        EndianHint::Be => "from_be_bytes",
        EndianHint::Le => "from_le_bytes",
    };
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    // SCR-09P-03: the try_into receiver is a postfix context — operator- or
    // block-shaped sources keep their parens, value shapes stay bare
    // (`{ ... }.try_into()`, never the old layered `(({ ... })).try_into()`).
    super::super::generate_postfix_receiver(emitter, source)?;
    // The bounded carrier holds its initialized prefix in a `faber::OctetiN<N>`;
    // widen it to `Vec<u8>` before the fixed-width slice conversion.
    if bounded_source {
        emitter.writer.write(".to_octeti()");
    } else if super::conversion_source_needs_clone(emitter, source) {
        // The fixed-width `try_into` consumes the unbounded `Vec<u8>` receiver:
        // a named place is duplicated at this use so the binding survives its
        // later reads instead of moving on the first decode (E0382).
        emitter.writer.write(".clone()");
    }
    emitter.writer.write(".try_into().map(");
    emitter.writer.write(rust_ty);
    emitter.writer.write("::");
    emitter.writer.write(from);
    emitter.writer.write(")");
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
        ResultAbort::Ok,
    )
}

/// `octeti ↦ f16|bf16 via be|le`: the fixed-width unpack of
/// [`generate_bytes_endian_number_expr`], with the two bytes read as the
/// `u16` half pattern and decoded through the runtime bit codec (exact for
/// every pattern, NaN payloads included) into the `f32` carrier.
fn generate_bytes_endian_half_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: radix_types::NumericWidth,
    bounded_source: bool,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(CodegenError {
            message: "endian read requires Be or Le".to_owned(),
            args: Vec::new(),
        });
    };
    let Some((bits_to_value, _)) =
        super::bytes_tensor::half_codec(&Type::SizedNumeric(Primitive::Float, width))
    else {
        return Err(CodegenError {
            message: "endian read requires a half-float target".to_owned(),
            args: Vec::new(),
        });
    };
    let from = match hint {
        EndianHint::Be => "from_be_bytes",
        EndianHint::Le => "from_le_bytes",
    };
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    super::super::generate_postfix_receiver(emitter, source)?;
    if bounded_source {
        emitter.writer.write(".to_octeti()");
    } else if super::conversion_source_needs_clone(emitter, source) {
        emitter.writer.write(".clone()");
    }
    emitter.writer.write(
        &format!(".try_into().map(|half_bytes: [u8; 2]| faber::float::{bits_to_value}(u16::{from}(half_bytes)))"),
    );
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
        ResultAbort::Ok,
    )
}

enum ParseOutcomeStyle {
    Angle,
    Paren,
    /// A guard block whose tail is already the `Result`: no closing suffix,
    /// and the unwrap spelling attaches to the block.
    Plain,
}

fn write_parse_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
    style: ParseOutcomeStyle,
) -> Result<(), CodegenError> {
    let (close, unwrap_close) = match style {
        ParseOutcomeStyle::Angle => (">()", ">().unwrap()"),
        ParseOutcomeStyle::Paren => (")", ").unwrap()"),
        ParseOutcomeStyle::Plain => ("", ".unwrap()"),
    };
    if let Some(recovery) = recovery {
        emitter.writer.write(close);
        return write_recovery_fallback(emitter, FailureCarrier::Result, recovery, |emitter| {
            generate_parse_recovery_expr(emitter, recovery, target_ty)
        });
    }
    // A bare `numerus` (`int`) has no width of its own to range-check, so an
    // uncaught parse failure is the conversion trap (its own fault code and
    // exit class) rather than a raw `Option::unwrap` abort. `⊥`, handled and
    // `⇥` routes keep their ladders below.
    if conversion_aborts(emitter, recovery) && plain_integer_target(emitter, target_ty) {
        emitter.writer.write(close);
        emitter.writer.write(".ok()");
        return write_option_conversion_outcome(
            emitter,
            mark,
            None,
            "text to integer conversion failed",
        );
    }
    let fault_target = parse_fault_target_name(emitter, target_ty);
    write_parse_conversion_outcome(
        emitter,
        recovery,
        close,
        unwrap_close,
        integer_parse_target_name(emitter, target_ty)
            .filter(|(_, unsigned)| !*unsigned)
            .map(|(name, _)| name)
            .as_deref(),
        fault_target,
    )
}

fn parse_fault_target_name(emitter: &ExprEmitter<'_, '_>, target_ty: TypeId) -> &'static str {
    let ty = emitter.types.peel_access_marker(target_ty).1;
    match type_from_id(ty, emitter.types) {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _) => "integer",
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => "float",
        _ => "target",
    }
}

/// Whether the parse target is the bare `numerus` (`int`) carrier, whose
/// failure the conversion trap names instead of a width's range failure.
fn plain_integer_target(emitter: &ExprEmitter<'_, '_>, target_ty: TypeId) -> bool {
    let ty = emitter.types.peel_access_marker(target_ty).1;
    matches!(
        type_from_id(ty, emitter.types),
        Type::Primitive(Primitive::Int | Primitive::Signed)
    )
}

/// The Faber name of an integer parse target (`numerus`) and whether the
/// width is unsigned, when the target is an integer width at all — float
/// parses keep the plain unwrap spelling.
fn integer_parse_target_name(
    emitter: &ExprEmitter<'_, '_>,
    target_ty: TypeId,
) -> Option<(String, bool)> {
    let ty = emitter.types.peel_access_marker(target_ty).1;
    match type_from_id(ty, emitter.types) {
        Type::SizedNumeric(Primitive::Int, width)
            if !width.is_decimal() && !width.is_unbounded() =>
        {
            Some(("integer".to_owned(), !width.is_signed_int()))
        }
        _ => None,
    }
}

/// Rebind a parsed carrier as a range-checked result for the outcome ladder.
fn write_parse_exact_guard(emitter: &mut ExprEmitter<'_, '_>, exact_range: (i128, i128)) {
    let (lo, hi) = exact_range;
    emitter.writer.write(&format!(
        "let __parse_val = __parse_val.map_err(|e| e.to_string()).and_then(|__v| \
         if (__v as i128) < {lo}_i128 {{ Err(\"number too small to fit in target type\".to_owned()) }} \
         else if (__v as i128) > {hi}_i128 {{ Err(\"number too large to fit in target type\".to_owned()) }} \
         else {{ Ok(__v) }}); "
    ));
}

pub(super) fn generate_parse_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: &str,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
    exact_range: Option<(i128, i128)>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_parse(emitter, recovery)?;
    if conversion_aborts(emitter, recovery)
        && let Some(value) = parsed_literal_value(emitter, source, target, 10, exact_range)
    {
        emitter.writer.write(&value);
        return Ok(());
    }
    // `⊥` default supplies a value; absent recovery aborts or propagates per
    // the active emission context (see ERROR POLICY above).
    let mark = begin_handled_conversion_match(emitter, recovery);
    // An uncaught unsigned parse reads a negative text as the range failure,
    // so the source binds once and the abort path can inspect it for the
    // sign; recovery, handled and propagating routes keep their spellings.
    let routes_failure = recovery.is_some()
        || emitter.policy.handled_result_label.is_some()
        || conversion_propagates(emitter, recovery);
    let unsigned_integer = if routes_failure {
        None
    } else {
        integer_parse_target_name(emitter, target_ty).filter(|(_, unsigned)| *unsigned)
    };
    if let Some((to_name, _)) = &unsigned_integer {
        emitter.writer.write("{ let __parse_src = (");
        emitter.generate_narrowed_use(source)?;
        if let Some(exact_range) = exact_range {
            let (lo, hi) = exact_range;
            emitter.writer.write(&format!(
                ").to_string(); {{ let __parse_val = __parse_src.parse::<{target}>(); \
                 if let Ok(__v) = __parse_val {{ \
                 if (__v as i128) < {lo}_i128 || (__v as i128) > {hi}_i128 {{ \
                 faber::trap::fail(faber::Trap::OutOfRange(\"text\", \"{to_name}\")) }} }} \
                 __parse_val }}.unwrap_or_else(|__e| {{ \
                 let __t = __e.to_string(); \
                 if __t.contains(\"too large\") || __t.contains(\"too small\") \
                 || __parse_src.trim_start().starts_with('-') {{ \
                 faber::trap::fail(faber::Trap::OutOfRange(\"text\", \"{to_name}\")) }} \
                 else {{ \
                 faber::trap::fail(faber::Trap::Conversion(\"text\", \"{to_name}\")) \
                 }} }}) }}"
            ));
            return Ok(());
        }
        emitter.writer.write(&format!(
            ").to_string(); __parse_src.parse::<{target}>().unwrap_or_else(|__e| {{ \
             let __t = __e.to_string(); \
             if __t.contains(\"too large\") || __t.contains(\"too small\") \
             || __parse_src.trim_start().starts_with('-') {{ \
             faber::trap::fail(faber::Trap::OutOfRange(\"text\", \"{to_name}\")) }} \
             else {{ \
             faber::trap::fail(faber::Trap::Conversion(\"text\", \"{to_name}\")) \
             }} }}) }}"
        ));
        return Ok(());
    }
    let bounded_text = source_is_bounded_text(source, emitter.types);
    if let Some(exact_range) = exact_range {
        emitter.writer.write("{ let __parse_val = (");
        emitter.generate_narrowed_use(source)?;
        if bounded_text {
            emitter.writer.write(").to_textus().parse::<");
        } else {
            emitter.writer.write(").parse::<");
        }
        emitter.writer.write(target);
        emitter.writer.write(">(); ");
        write_parse_exact_guard(emitter, exact_range);
        emitter.writer.write("__parse_val }");
        write_parse_outcome(emitter, mark, target_ty, recovery, ParseOutcomeStyle::Plain)?;
        return Ok(());
    }
    if bounded_text {
        emitter.writer.write("(");
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write(").to_textus().parse::<");
    } else {
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write(".parse::<");
    }

    emitter.writer.write(target);
    write_parse_outcome(emitter, mark, target_ty, recovery, ParseOutcomeStyle::Angle)
}

fn source_is_bounded_text(source: &HirExpression, types: &TypeTable) -> bool {
    source.ty.is_some_and(|ty| {
        let (_, payload) = types.peel_access_marker(ty);
        let payload = crate::type_shape::option_inner_or_self(payload, types);
        matches!(
            type_from_id(payload, types),
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        )
    })
}

pub(super) fn generate_radix_parse_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    radix: u32,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
    width: &str,
    exact_range: Option<(i128, i128)>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_parse(emitter, recovery)?;
    if conversion_aborts(emitter, recovery)
        && let Some(value) = parsed_literal_value(emitter, source, width, radix, exact_range)
    {
        emitter.writer.write(&value);
        return Ok(());
    }
    let bounded_text = source_is_bounded_text(source, emitter.types);
    let mark = begin_handled_conversion_match(emitter, recovery);
    if let Some(exact_range) = exact_range {
        emitter.writer.write("{ let __parse_val = ");
        emitter.writer.write(width);
        emitter.writer.write("::from_str_radix(&(");
        emitter.generate_narrowed_use(source)?;
        if bounded_text {
            emitter.writer.write(").to_textus()");
        } else {
            emitter.writer.write(")");
        }
        emitter.writer.write(&format!(", {radix}); "));
        write_parse_exact_guard(emitter, exact_range);
        emitter.writer.write("__parse_val }");
        write_parse_outcome(emitter, mark, target_ty, recovery, ParseOutcomeStyle::Plain)?;
        return Ok(());
    }
    emitter.writer.write(width);
    emitter.writer.write("::from_str_radix(&(");
    emitter.generate_narrowed_use(source)?;
    if bounded_text {
        emitter.writer.write(").to_textus(), ");
    } else {
        emitter.writer.write("), ");
    }

    emitter.writer.write(&radix.to_string());
    write_parse_outcome(emitter, mark, target_ty, recovery, ParseOutcomeStyle::Paren)
}

/// The typed Rust literal a text-literal `source` parses to as `target`, or
/// `None` when the source is not a text literal, the target is not a plain
/// integer or `f32`/`f64` width, or the literal does not parse (that parse
/// keeps its runtime failure path). Integers follow `from_str_radix`, floats
/// follow `str::parse`; a negative value is parenthesised for method and cast
/// receivers.
fn parsed_literal_value(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: &str,
    radix: u32,
    exact_range: Option<(i128, i128)>,
) -> Option<String> {
    let HirExpressionKind::Literal(HirLiteral::String(sym)) = &source.kind else {
        return None;
    };
    let text = crate::expr::literal::decoded_text_payload(emitter.codegen, *sym);
    let rendered = match target {
        "f32" => text
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| format!("{v:?}")),
        "f64" => text
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| format!("{v:?}")),
        _ => parsed_int_literal(target, &text, radix),
    }?;
    // A non-native width's folded literal must sit inside the width's own
    // range: an out-of-range text keeps the runtime parse, which traps.
    if let Some((lo, hi)) = exact_range
        && !rendered
            .parse::<i128>()
            .is_ok_and(|value| value >= lo && value <= hi)
    {
        return None;
    }
    Some(if rendered.starts_with('-') {
        format!("({rendered}_{target})")
    } else {
        format!("{rendered}_{target}")
    })
}

fn parsed_int_literal(width: &str, text: &str, radix: u32) -> Option<String> {
    macro_rules! fold {
        ($($ty:ident),*) => {{
            $(
                if width == stringify!($ty) {
                    return $ty::from_str_radix(text, radix).ok().map(|v| v.to_string());
                }
            )*
            None
        }};
    }
    fold!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    )
}

fn generate_parse_recovery_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    recovery: &HirExpression,
    target_ty: TypeId,
) -> Result<(), CodegenError> {
    if matches!(
        crate::float_cell::bare_view(emitter.types, target_ty),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) && let HirExpressionKind::Literal(HirLiteral::Int(value)) = recovery.kind
    {
        emitter.writer.write(&format!("{value}.0"));
        return Ok(());
    }

    write_recovery_value_as(emitter, recovery, None)
}

/// Emit `try_from_*(&source)` with Faber's `⊥` default / `expect` narrowing contract.
pub(super) fn generate_try_from_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    call_prefix: &str,
    expect_message: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write(call_prefix);
    emitter.expr(source)?;
    // `Ascii::try_from_*` report failure as an `Option`; the bounded carriers
    // report a `Result`.
    let abort = if call_prefix.starts_with("faber::Ascii::") {
        ResultAbort::Some
    } else {
        ResultAbort::Ok
    };
    write_closed_result_conversion_outcome(emitter, mark, recovery, expect_message, abort)
}

/// How a list of code units decodes to `textus`: the call text written before
/// and after the source, producing a `Result` whose `Ok` side is text.
#[derive(Clone, Copy)]
pub(super) enum TextDecoder {
    /// `octeti ↦ textus`: UTF-8.
    Utf8,
    /// `lista<b16> ↦ textus`: UTF-16, failing on an unpaired surrogate.
    Utf16,
    /// `lista<b32> ↦ textus`: UTF-32, failing on a value that is not a scalar.
    Utf32,
}

impl TextDecoder {
    fn open(self) -> &'static str {
        match self {
            Self::Utf8 => "std::str::from_utf8(&",
            Self::Utf16 => "String::from_utf16(&",
            Self::Utf32 => "(&",
        }
    }

    fn close(self) -> &'static str {
        match self {
            Self::Utf8 | Self::Utf16 => ")",
            Self::Utf32 => {
                ").iter().map(|unit| char::from_u32(u32::from(*unit)).ok_or(\"invalid UTF-32 scalar\")).collect::<Result<String, &str>>()"
            }
        }
    }
}

/// Emit a decode of `source` to `textus` with optional owned `textus` recovery value.
pub(super) fn generate_text_decode_to_text(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    decoder: TextDecoder,
    expect_message: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write(decoder.open());
    emitter.expr(source)?;
    if let Some(recovery) = recovery {
        let text_ty = emitter.types.primitive(radix_types::Primitive::String);
        emitter
            .writer
            .write(&format!("{}.map(|s| s.to_owned())", decoder.close()));
        write_recovery_fallback(emitter, FailureCarrier::Result, recovery, |emitter| {
            write_recovery_value_as(emitter, recovery, Some(text_ty))
        })?;
    } else if let Some(label) = emitter.policy.handled_result_label {
        emitter.writer.write(&format!(
            "{}.map(|s| s.to_owned()).map_err(|e| e.to_string())",
            decoder.close()
        ));
        write_handled_match_suffix(emitter, label)?;
    } else if conversion_propagates(emitter, recovery) {
        emitter.writer.write(&format!(
            "{}.map_err(|e| e.to_string())?.to_owned()",
            decoder.close()
        ));
    } else {
        emitter.writer.write(decoder.close());
        if matches!(decoder, TextDecoder::Utf8) {
            emitter.writer.write(".ok()");
            wrap_some(emitter.writer, mark, expect_message);
        } else {
            wrap_ok(emitter.writer, mark, expect_message);
        }
        emitter.writer.write(".to_owned()");
    }
    Ok(())
}

/// Emit `std::str::from_utf8(&source)` with optional owned `textus` recovery value.
pub(super) fn generate_utf8_decode_to_text(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    expect_message: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    generate_text_decode_to_text(emitter, source, TextDecoder::Utf8, expect_message, recovery)
}

/// `textus ↦ bivalens` / `ascii ↦ bivalens` parses exactly the code locale's two
/// words (operator ruling 2026-10-15): the true word is `true`, the false word
/// is `false`, anything else is the recovery value or, with none, a trap.
pub(super) fn generate_text_bool_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_parse(emitter, recovery)?;
    let (true_word, false_word) = {
        let tokens = emitter.codegen.display_tokens();
        (tokens.true_.clone(), tokens.false_.clone())
    };
    let handled = recovery.is_none() && emitter.policy.handled_result_label.is_some();
    if handled {
        begin_handled_conversion_match(emitter, recovery);
    }
    emitter.writer.write("{ let s: &str = &(");
    emitter.expr(source)?;
    emitter.writer.write("); match s { ");
    write_rust_string_literal(&true_word, emitter.writer);
    emitter.writer.write(if handled {
        " => Ok::<bool, &str>(true), "
    } else {
        " => true, "
    });
    write_rust_string_literal(&false_word, emitter.writer);
    emitter.writer.write(if handled {
        " => Ok::<bool, &str>(false), _ => "
    } else {
        " => false, _ => "
    });
    if let Some(fb) = recovery {
        write_recovery_value_as(emitter, fb, None)?;
    } else if handled {
        emitter
            .writer
            .write("Err(\"text to bool conversion failed\")");
    } else {
        emitter
            .writer
            .write(&crate::expr::trap_form::raise_conversion("text", "bool"));
    }
    emitter.writer.write(" } }");
    if handled {
        write_parse_conversion_outcome(emitter, None, "", ".unwrap()", None, "bool")?;
    }
    Ok(())
}

/// `textus ↦ regex` / `ascii ↦ regex`: `faber::Regex::new` validates and
/// compiles, so the conversion is failable (RD-1, RD-9) and follows the same
/// recovery posture as every other failable `↦`: a handler match, `?`
/// propagation through the `textus` channel, or an abort.
pub(super) fn generate_regex_conversion_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    begin_handled_conversion_match(emitter, recovery);
    if conversion_aborts(emitter, recovery) {
        // Nothing recovers or propagates the rejection: the runtime
        // constructor compiles the pattern and traps on a bad one.
        emitter
            .writer
            .write(&format!("{}(", runtime_helper(&REGEX_COMPILE_OR_TRAP)));
        write_regex_pattern_arg(emitter, source)?;
        emitter.writer.write(")");
        return Ok(());
    }
    emitter.writer.write("faber::Regex::new(");
    write_regex_pattern_arg(emitter, source)?;
    // The abort form is handled above, so the third spelling is never written.
    write_parse_conversion_outcome(emitter, recovery, ")", ")", None, "regex")
}

/// The `&str` pattern argument. Literal sources are decoded and written as one
/// Rust string literal: the symbol is the raw string-literal source, and a
/// `textus ↦ regex` conversion must see the decoded value (`\\d+` is `\d+`).
fn write_regex_pattern_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    match &source.kind {
        HirExpressionKind::Literal(HirLiteral::Regex(pattern, flags)) => {
            let pattern_text =
                super::super::literal::decoded_text_payload(emitter.codegen, *pattern);
            let regex_pattern = apply_regex_flags(
                &pattern_text,
                flags.map(|f| emitter.codegen.resolve_symbol(f)),
            );
            write_rust_string_literal(&regex_pattern, emitter.writer);
        }
        HirExpressionKind::Literal(HirLiteral::String(pattern) | HirLiteral::Ascii(pattern)) => {
            let pattern_text =
                super::super::literal::decoded_text_payload(emitter.codegen, *pattern);
            write_rust_string_literal(&pattern_text, emitter.writer);
        }
        _ => {
            emitter.expr(source)?;
            if source.ty.is_some_and(|ty| {
                matches!(emitter.types.get(ty), Type::Primitive(Primitive::Ascii))
            }) {
                emitter.writer.write(".as_ref()");
            } else {
                emitter.writer.write(".as_str()");
            }
        }
    }
    Ok(())
}

/// WHY: `intervallum<A> ↦ intervallum<B>` converts each bound through the same
/// scalar cast path as `A ↦ B`. Never cast the interval carrier itself with
/// `as Intervallum<B>` — that is not a valid Rust conversion.
pub(super) fn generate_range_bound_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_bound: TypeId,
    target_range: TypeId,
    target_bound: TypeId,
    _recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if emitter.types.equals(source_bound, target_bound) {
        return emitter.expr(source);
    }

    let target_text = type_to_rust(emitter.codegen, target_range, emitter.types);
    let bound_text = type_to_rust(emitter.codegen, target_bound, emitter.types);

    // Reconstruct with bound-wise conversion. Use a typed let so the path
    // does not need `Intervallum::<T> { ... }` turbofish in expression position.
    emitter.writer.write("{ let __intervallum_src = ");
    emitter.expr(source)?;
    emitter.writer.write("; let __intervallum_out: ");
    emitter.writer.write(&target_text);
    emitter
        .writer
        .write(" = faber::Intervallum { initium: (__intervallum_src.initium as ");
    emitter.writer.write(&bound_text);
    emitter
        .writer
        .write("), finis: (__intervallum_src.finis as ");
    emitter.writer.write(&bound_text);
    emitter
        .writer
        .write("), kind: __intervallum_src.kind }; __intervallum_out }");
    Ok(())
}

/// WHY: `intervallum<T> ↦ lista<T>` materializes per the range's declared inclusivity.
pub(super) fn generate_range_materialize_list(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.expr(source)?;
    emitter.writer.write(".ad_lista()");
    Ok(())
}

/// WHY: `intervallum<T> ↦ tensor<T>` builds a 1-d tensor via the same materialization as `lista`.
pub(super) fn generate_range_materialize_tensor(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.expr(source)?;
    emitter.writer.write(".ad_tensor()");
    Ok(())
}

/// Recognize the compiler-owned `sermo` builtin at codegen time. Relies on the
/// struct's registered symbol name, which is "sermo" from
/// `builtins::frame_types`. String comparison is safe because the resolver
/// deduplicates type names; no unrelated user struct can bind the same
/// builtin name.
pub(super) fn is_stream_type(codegen: &RustCodegen<'_>, ty: &Type) -> bool {
    match ty {
        Type::Struct(def_id) => codegen.is_frame_stream_def(*def_id),
        _ => false,
    }
}

/// `sermo ↦ T` materialization codegen. Wraps the source in a `let mut`
/// binding so the drain loop can borrow mutably regardless of source shape.
/// Dispatches through the single shared runtime-helper table owned by
/// `expr::call` (S07-3) — the provider `lege<T>` drain path uses the same
/// table — failing closed when an instans target has no runtime precision.
pub(super) fn generate_stream_materialize_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    _source_ty: &Type,
    target: TypeId,
    target_resolved: &Type,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    emitter.writer.write("{ let mut sermo_frame = ");
    emitter.expr(source)?;
    // WHY: a `sermo` binding is a shared handle (R1 alias); materializing it
    // must not consume the binding, which may still be read or `close()`d.
    if matches!(source.kind, HirExpressionKind::Path(_)) {
        emitter.writer.write(".clone()");
    }
    emitter.writer.write("; ");

    let helper =
        super::super::call::stream_materialize_helper_for_type(emitter, target, target_resolved)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write(&helper);
    match materialize_failure_route(emitter, recovery) {
        Some(route) => write_frame_fault_row_outcome(emitter, mark, route)?,
        None => write_result_conversion_outcome_at(
            emitter,
            mark,
            recovery,
            "channel materialization failed",
            ResultAbort::Frame,
        )?,
    }
    emitter.writer.write(" }");
    Ok(())
}

/// How the `FrameError` of a bare failable `sermo ↦ T` crosses into the
/// active alternate exit, when it does not abort at the site.
enum FrameFaultRoute {
    /// The channel is the dynamic `valor` carrier (or the `ignotum` escape),
    /// which accepts the `{kind, path}` record whole: no registered row.
    Direct,
    /// A registered `valor ↦ E` row converts the record to the declared fault.
    RegisteredRow(DefId),
}

/// The route for the active alternate exit, when a bare failable
/// materialization propagates into a non-text channel. `Some` means the frame
/// failure crosses as the `{kind, path}` record; `RegisteredRow` wraps it in
/// the declared row, `Direct` hands it to a `valor`/`ignotum` channel as-is.
/// `None` preserves the pre-existing trap/`?` ladder when the channel takes
/// neither spelling (notably a `textus` channel).
fn materialize_failure_route(
    emitter: &ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
) -> Option<FrameFaultRoute> {
    if recovery.is_some() {
        return None;
    }
    let error_ty = emitter.codegen.current_err_ty()?;
    if error_ty_is_frame_fault_record_channel(emitter, error_ty) {
        return Some(FrameFaultRoute::Direct);
    }
    emitter
        .codegen
        .conversion_row_for(
            emitter.types,
            emitter.types.primitive(Primitive::Value),
            error_ty,
        )
        .map(FrameFaultRoute::RegisteredRow)
}

/// Whether the active alternate-exit channel resolves (through aliases) to
/// the dynamic `valor` carrier or the `ignotum` escape, which both accept the
/// bare leaf record without a converting row.
fn error_ty_is_frame_fault_record_channel(emitter: &ExprEmitter<'_, '_>, error_ty: TypeId) -> bool {
    let mut current = error_ty;
    loop {
        match emitter.types.get(current) {
            Type::Alias(_, resolved) => current = *resolved,
            Type::Primitive(Primitive::Value | Primitive::Unknown) => return true,
            _ => return false,
        }
    }
}

/// Emit the failure edge of a bare `sermo ↦ T` through the active route:
/// `.map_err(|e| <row>(faber::Valor::Tabula(<kind, path>)))` for a registered
/// row (a failable row is `match`ed so either outcome is the fault), or
/// `.map_err(|e| faber::Valor::Tabula(<kind, path>))` when the channel IS
/// `valor`/`ignotum` — followed by the active exit (`?`, handled `fac` break,
/// or the trap). The record carries exactly the two leaf facts; platform text
/// never enters it.
fn write_frame_fault_row_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    route: FrameFaultRoute,
) -> Result<(), CodegenError> {
    emitter.writer.write(".map_err(|e| ");
    match route {
        FrameFaultRoute::RegisteredRow(row) => {
            // WHY: a failable row's own `⇥` composes into the active sink, so
            // both of its outcomes are an error value for that sink.
            let failable = emitter.codegen.conversion_row_is_failable(row);
            if failable {
                emitter.writer.write("match ");
            }
            emitter.writer.write(emitter.codegen.resolve_def(row));
            emitter.writer.write("(");
            write_frame_fault_value(emitter);
            emitter.writer.write(")");
            if failable {
                emitter
                    .writer
                    .write(" { Ok(fault) => fault, Err(fault) => fault }");
            }
            emitter.writer.write(")");
        }
        FrameFaultRoute::Direct => {
            write_frame_fault_value(emitter);
            emitter.writer.write(")");
        }
    }
    if let Some(label) = emitter.policy.handled_result_label {
        write_handled_match_suffix(emitter, label)?;
    } else if emitter.policy.permits_question_mark() {
        emitter.writer.write("?");
    } else {
        wrap_ok(emitter.writer, mark, "channel materialization failed");
    }
    Ok(())
}

/// The `{kind, path}` failure record as the dynamic `valor` carrier, built
/// from the `FrameError` accessors (unit 341d49e1-3).
fn write_frame_fault_value(emitter: &mut ExprEmitter<'_, '_>) {
    // Database failures carry more facts than the legacy I/O kind/path pair.
    emitter.writer.write("e.database_fault().map_or_else(|| ");
    emitter.writer.write(
        "faber::Valor::Tabula(std::collections::BTreeMap::from([(String::from(\"kind\"), faber::Valor::Textus(e.fault_kind().unwrap_or_default().to_owned())), (String::from(\"path\"), faber::Valor::Textus(e.fault_path().unwrap_or_default().to_owned()))]).into())",
    );
    emitter.writer.write(", faber::leaf::database_fault_value)");
}

#[cfg(test)]
#[path = "scalar_test.rs"]
mod tests;
