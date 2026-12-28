//! Literal, assertion, panic, and throw emission for the Rust backend.
//!
//! Literals are intentionally emitted close to Rust's native surface: numbers
//! are printed as numeric tokens, Faber strings become escaped Rust string
//! literals, `nihil` becomes `None`, and regex literals construct generated
//! `faber::Regex` values that preserve pattern text for standalone `rustc`
//! harnesses.
//!
//! TARGET DETAILS
//! ==============
//! - Regex flags are filtered to the inline modifiers accepted by the canonical
//!   Rust regex crate spelling, then preserved in the generated helper.
//! - Unknown regex flags are ignored rather than translated to unsupported
//!   behavior.
//! - `throw` becomes `Err(E_rust)` only inside failable non-entry functions
//!   where propagation has not been suppressed; otherwise it lowers to panic.

use super::super::types::throw_payload_stringifies;
use super::trap_form::{self, TrapKind};
use super::{
    CodeWriter, CodegenError, ExprEmitter, HirExpression, HirExpressionKind, HirLiteral,
    RustCodegen, type_from_id,
};
use crate::runtime_spelling::runtime_helper;
use crate::type_shape::type_is_dynamic_value_storage;
use radix_codegen_shared::runtime_api::REGEX_LITERAL_OR_TRAP;
use radix_runtime_contract::trap::text::ASSERTION_FAILED;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn decoded_ascii_payload(
    codegen: &RustCodegen<'_>,
    sym: radix_lexer::Symbol,
) -> Result<String, CodegenError> {
    let raw = codegen.resolve_symbol(sym);
    radix_lexer::ascii_literal::decode_ascii_literal(raw).map_err(|err| CodegenError {
        message: format!("ascii literal failed codegen validation: {err:?}"),
        args: Vec::new(),
    })
}

pub(crate) fn decoded_text_payload(codegen: &RustCodegen<'_>, sym: radix_lexer::Symbol) -> String {
    let raw = codegen.resolve_symbol(sym);
    radix_lexer::string_literal::decode_textus_literal(raw)
}

fn bounded_ascii_capacity(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> Option<String> {
    let ty = crate::type_shape::option_inner_or_self(ty, types);
    let (_, ty) = types.peel_access_marker(ty);
    let Type::BoundedAscii { capacity } = types.get(ty) else {
        return None;
    };
    Some(crate::figura::format_figura(
        *capacity,
        types,
        codegen.interner(),
    ))
}

pub(super) fn bounded_ascii_capacity_for_type(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> Option<String> {
    bounded_ascii_capacity(codegen, ty, types)
}

pub(super) fn bounded_string_capacity_for_type(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> Option<String> {
    bounded_string_capacity(codegen, ty, types)
}

fn bounded_string_capacity(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> Option<String> {
    let ty = crate::type_shape::option_inner_or_self(ty, types);
    let (_, ty) = types.peel_access_marker(ty);
    let Type::BoundedString { capacity } = types.get(ty) else {
        return None;
    };
    Some(crate::figura::format_figura(
        *capacity,
        types,
        codegen.interner(),
    ))
}

fn decoded_bytes_payload(
    codegen: &RustCodegen<'_>,
    sym: radix_lexer::Symbol,
) -> Result<Vec<u8>, CodegenError> {
    let raw = codegen.resolve_symbol(sym);
    radix_lexer::byte_literal::decode_hex_bytes(raw).map_err(|err| CodegenError {
        message: format!("list<b8> literal failed codegen validation: {err:?}"),
        args: Vec::new(),
    })
}

/// Emit a compile-time JSON value literal as a prelude `faber::Valor` constant
/// tree. The value representation is inlined (not `faber::Valor`) so
/// generated programs stay self-contained. Objects build a `HashMap` in a
/// block expression; arrays use `vec![...]`; scalars map to the matching
/// `faber::Valor` variant. See `docs/factory/inline-json-valor/contract.md`.
pub(crate) fn write_json_value(
    codegen: &RustCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) {
    use radix_syntax::JsonValue;
    match value {
        JsonValue::Object(members) => {
            let value_ty = codegen.value_rust_ident();
            writer.write(&format!(
                "faber::Valor::Tabula(faber::Tabula::new({{ let mut __m = std::collections::BTreeMap::<String, {value_ty}>::new(); ",
            ));
            for member in members {
                let key = codegen.resolve_symbol(member.key);
                writer.write("__m.insert(");
                write_rust_string_literal(key, writer);
                write_owned_text_suffix(writer);
                writer.write(", ");
                write_json_value(codegen, &member.value, writer);
                writer.write("); ");
            }
            writer.write("__m }))");
        }
        JsonValue::Array(elements) => {
            writer.write("faber::Valor::Lista(vec![");
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                write_json_value(codegen, element, writer);
            }
            writer.write("])");
        }
        JsonValue::String(sym) => {
            writer.write("faber::Valor::Textus(");
            write_rust_string_literal(codegen.resolve_symbol(*sym), writer);
            write_owned_text_suffix(writer);
            writer.write(")");
        }
        JsonValue::Int(n) => {
            writer.write(&format!("faber::Valor::Numerus({n}i64)"));
        }
        JsonValue::Float(n) => {
            writer.write(&format!("faber::Valor::Fractus({n}_f64)"));
        }
        JsonValue::Bool(b) => {
            writer.write(&format!("faber::Valor::Bivalens({b})"));
        }
        JsonValue::Null => {
            writer.write("faber::Valor::Nihil");
        }
    }
}

/// Emit a JSON value literal as a real `HashMap<K, V>` constant when ascribed to
/// `tabula<K, V>` (contract §9). Keys are JSON strings emitted as Rust string
/// literals matching `K`; values are emitted according to `V` — scalars map to
/// their Rust literal form, and nested objects/arrays reuse the `valor` emitter
/// (only valid when `V` is `valor`, already validated by the typecheck pass).
pub(crate) fn write_json_value_as_map(
    codegen: &RustCodegen<'_>,
    types: &radix_types::TypeTable,
    writer: &mut CodeWriter,
    value: &radix_syntax::JsonValue,
    key_ty: radix_types::TypeId,
    value_ty: radix_types::TypeId,
) -> Result<(), CodegenError> {
    use radix_syntax::JsonValue;
    let JsonValue::Object(members) = value else {
        return Err(CodegenError {
            message: "only JSON objects can ascribe to tabula<K,V>".to_owned(),
            args: Vec::new(),
        });
    };
    let key_rust = crate::types::type_to_rust(codegen, key_ty, types);
    let value_rust = crate::types::type_to_rust(codegen, value_ty, types);
    writer.write("{ let mut __m = std::collections::HashMap::<");
    writer.write(&key_rust);
    writer.write(", ");
    writer.write(&value_rust);
    writer.write(">::new(); ");
    for member in members {
        writer.write("__m.insert(");
        // JSON keys are always text; emit as a Rust string literal.
        write_rust_string_literal(codegen.resolve_symbol(member.key), writer);
        write_owned_text_suffix(writer);
        writer.write(", ");
        write_json_value_as_typed_rust(codegen, types, writer, &member.value, value_ty)?;
        writer.write("); ");
    }
    writer.write("__m }");
    Ok(())
}

/// Emit one JSON value as a Rust expression typed for `value_ty`. Scalars map
/// to their literal form; nested objects/arrays reuse the `valor` `faber::Valor`
/// emitter (valid only when `value_ty` is `valor`).
fn write_json_value_as_typed_rust(
    codegen: &RustCodegen<'_>,
    types: &radix_types::TypeTable,
    writer: &mut CodeWriter,
    value: &radix_syntax::JsonValue,
    value_ty: radix_types::TypeId,
) -> Result<(), CodegenError> {
    // If the target is value, reuse the faber::value emitter for any shape.
    if matches!(
        type_from_id(value_ty, types),
        radix_types::Type::Primitive(radix_types::Primitive::Value)
    ) {
        write_json_value(codegen, value, writer);
        return Ok(());
    }
    // need f4d9d5de: a `T ∪ none` value slot stores `Option<T>`; `null` is
    // `None` and any other member is `Some(<typed>)`.
    if crate::type_shape::type_id_is_option(value_ty, types) {
        if matches!(value, radix_syntax::JsonValue::Null) {
            writer.write("None");
            return Ok(());
        }
        let inner = crate::type_shape::option_inner_or_self(value_ty, types);
        writer.write("Some(");
        write_json_value_as_typed_rust(codegen, types, writer, value, inner)?;
        writer.write(")");
        return Ok(());
    }
    // A primitive union (and `ignotum`) lowers to the same `faber::Valor`
    // carrier as `valor`, so each scalar boxes into its variant. Nullable
    // unions took the `Option` arm above.
    if type_is_dynamic_value_storage(value_ty, types) {
        write_json_value(codegen, value, writer);
        return Ok(());
    }
    // An `inf` slot is a `faber::Magnus`; a JSON integer widens into it exactly.
    if let radix_syntax::JsonValue::Int(n) = value
        && super::big_integer_int::is_inf_type(types, value_ty)
    {
        writer.write(&format!("faber::Magnus::from_i128({n}_i128)"));
        return Ok(());
    }
    match value {
        radix_syntax::JsonValue::Int(n) => writer.write(&format!("{n}i64")),
        radix_syntax::JsonValue::Float(n) => writer.write(&format!("{n}_f64")),
        radix_syntax::JsonValue::String(sym) => {
            write_rust_string_literal(codegen.resolve_symbol(*sym), writer);
            write_owned_text_suffix(writer);
        }
        radix_syntax::JsonValue::Bool(b) => writer.write(&format!("{b}")),
        radix_syntax::JsonValue::Null => {
            return Err(CodegenError {
                message: "null JSON value cannot ascribe to a non-valor tabula value type"
                    .to_owned(),
                args: Vec::new(),
            });
        }
        radix_syntax::JsonValue::Object(_) | radix_syntax::JsonValue::Array(_) => {
            return Err(CodegenError {
                message: "nested JSON value requires tabula value type valor".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

pub(super) fn apply_regex_flags(pattern: &str, flags: Option<&str>) -> String {
    // Rust regex exposes flags as inline modifiers. The frontend may preserve
    // broader source spellings, but this backend only emits modifiers the
    // target engine accepts.
    let Some(flags) = flags else {
        return pattern.to_owned();
    };

    let mapped: String = flags
        .chars()
        .filter(|flag| matches!(flag, 'i' | 'm' | 's' | 'u' | 'U' | 'x'))
        .collect();

    if mapped.is_empty() {
        pattern.to_owned()
    } else {
        format!("(?{mapped}){pattern}")
    }
}

/// Coerce a just-emitted `&str` (literal or `&'static str` const-name) to
/// owned `String` (`textus`). Whether to write this suffix is decided by
/// [`super::use_site_ownership`], not by a second predicate here.
pub(crate) fn write_owned_text_suffix(writer: &mut CodeWriter) {
    writer.write(".to_string()");
}

pub(super) fn write_rust_string_literal(text: &str, writer: &mut CodeWriter) {
    // Keep expression string escaping centralized so string and regex literal
    // emission do not drift in their Rust literal policy.
    writer.write("\"");
    for ch in text.chars() {
        match ch {
            '\\' => writer.write("\\\\"),
            '"' => writer.write("\\\""),
            '\n' => writer.write("\\n"),
            '\r' => writer.write("\\r"),
            '\t' => writer.write("\\t"),
            _ => writer.write(&ch.to_string()),
        }
    }
    writer.write("\"");
}
/// Emit an `octeti` literal as a borrowed byte slice (`&[0x.., …]`).
///
/// A Rust `const` item cannot build a heap `Vec` (E0015), so a const
/// `octeti` — a module constant or an embedded file (D8.10) — is a
/// `&'static [u8]`; use sites adapt it like a const list.
pub(super) fn generate_bytes_const_slice(
    codegen: &RustCodegen<'_>,
    sym: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("&");
    write_bytes_byte_list(codegen, sym, writer)
}

fn write_bytes_byte_list(
    codegen: &RustCodegen<'_>,
    sym: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bytes = decoded_bytes_payload(codegen, sym)?;
    writer.write("[");
    for (index, byte) in bytes.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(&format!("0x{byte:02x}"));
    }
    writer.write("]");
    Ok(())
}

/// Generate a Rust literal.
///
/// TRANSFORMS:
///   `HirLiteral::String("hello`") -> "hello" (with escaping)
///   `HirLiteral::Bool(true)`      -> true
///   `HirLiteral::Nil`             -> None
///
/// TARGET: Rust string escaping (\n, \t, \\, \").
pub(super) fn generate_literal(
    codegen: &RustCodegen<'_>,
    lit: &HirLiteral,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_literal_with_type(codegen, lit, None, None, writer)
}

/// Whether `lit` takes the `Magnus` literal path: a big integer only when its
/// slot is unbounded (or untyped), and a `numerus` literal only when its
/// checked target is the unbounded `inf` width. A `BigInt` stored into a
/// native ≤128-bit slot (e.g. `u128`) keeps the native carrier.
fn is_inf_literal(lit: &HirLiteral, ty: Option<TypeId>, types: Option<&TypeTable>) -> bool {
    match lit {
        HirLiteral::BigInt(_) => !ty.zip(types).is_some_and(|(ty, types)| {
            radix_types::numeric_width::numerus_integer_width(
                types,
                crate::type_shape::option_inner_or_self(ty, types),
            )
            .is_some_and(|width| !width.is_unbounded() && !width.is_over_128_int())
        }),
        // A literal stored into an `inf ∪ none` slot is painted with the
        // optional type; the literal itself is still the `inf` payload.
        HirLiteral::Int(_) => ty.zip(types).is_some_and(|(ty, types)| {
            super::big_integer_int::is_inf_type(
                types,
                crate::type_shape::option_inner_or_self(ty, types),
            )
        }),
        _ => false,
    }
}

/// Emit a literal with its already-checked semantic type. Bounded ASCII needs
/// that type to select the const-generic host carrier rather than the bare
/// `Ascii` carrier used by ordinary literals.
pub(super) fn generate_literal_with_type(
    codegen: &RustCodegen<'_>,
    lit: &HirLiteral,
    ty: Option<TypeId>,
    types: Option<&TypeTable>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_inf_literal(lit, ty, types) && super::big_integer_int::write_inf_literal(lit, writer)? {
        return Ok(());
    }
    match lit {
        HirLiteral::Int(n) | HirLiteral::IntText { value: n, .. }
            if let Some(width) = decimal_target_width(ty, types) =>
        {
            // A written integer constant beside a `d64` or in a `d64` slot is a
            // decimal: it emits the scaled carrier like a `2.0` literal does,
            // never the bare digit value (which would read as `10⁻⁸`).
            let Some(carrier) = i128::try_from(*n)
                .ok()
                .and_then(|mantissa| {
                    radix_codegen_shared::decimal::decimal_scale_factor(width)
                        .and_then(|factor| mantissa.checked_mul(factor))
                })
                .and_then(|carrier| {
                    radix_codegen_shared::decimal::carrier_in_width(carrier, width)
                })
            else {
                return Err(decimal_carrier_error(width));
            };
            write_decimal_carrier_value(carrier, width, writer)?;
        }
        HirLiteral::Int(n) | HirLiteral::IntText { value: n, .. } => {
            // Upper-half u64 magnitudes are only reachable with a `numerus<u64>`
            // target type (semantics rejects them for signed targets), so emit
            // an explicitly suffixed literal; smaller magnitudes keep the bare
            // spelling that infers to the surrounding annotated type.
            if *n > i64::MAX as u64 {
                writer.write(&format!("{n}u64"));
            } else {
                writer.write(&n.to_string());
            }
        }
        HirLiteral::BigInt(digits) => {
            // A digit string beyond `u64` that still fits a native ≤128-bit
            // slot (typically `u128`) emits as that carrier — not Magnus.
            let Some(width) = ty.zip(types).and_then(|(ty, types)| {
                radix_types::numeric_width::numerus_integer_width(
                    types,
                    crate::type_shape::option_inner_or_self(ty, types),
                )
            }) else {
                return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
            };
            if width.is_unbounded() || width.is_over_128_int() {
                return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
            }
            let Ok(value) = digits.parse::<u128>() else {
                return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
            };
            if width.is_unsigned_int() {
                let Some(bits) = width.int_bit_width() else {
                    return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
                };
                if bits < 128 && value >= (1u128 << bits) {
                    return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
                }
                let carrier = crate::types::numeric_carrier_rust_type(width);
                writer.write(&format!("{digits}_{carrier}"));
            } else {
                let Ok(signed) = i128::try_from(value) else {
                    return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
                };
                let Some((lo, hi)) = width.integer_range() else {
                    return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
                };
                if signed < lo || signed > hi {
                    return Err(radix_codegen_shared::big_literal_unsupported("HirRust"));
                }
                let carrier = crate::types::numeric_carrier_rust_type(width);
                writer.write(&format!("{digits}_{carrier}"));
            }
        }
        // decimal-widths D5: a text-carrying decimal literal typed to a
        // decimal width emits the scaled integer carrier; otherwise the f64
        // path keeps the historical float behavior byte-identical.
        HirLiteral::FloatText { text, .. } if let Some(width) = decimal_target_width(ty, types) => {
            let text = codegen.resolve_symbol(*text);
            write_decimal_carrier(text, width, writer)?;
        }
        HirLiteral::Infinity => {
            writer.write(&rust_float_literal(f64::INFINITY, ty, types));
        }
        HirLiteral::NaN => {
            writer.write(&rust_float_literal(f64::NAN, ty, types));
        }
        HirLiteral::Float(f) | HirLiteral::FloatText { value: f, .. } => {
            writer.write(&rust_float_literal(*f, ty, types));
        }
        HirLiteral::String(s) => {
            let decoded = decoded_text_payload(codegen, *s);
            let bounded_capacity = ty
                .and_then(|ty| types.and_then(|types| bounded_string_capacity(codegen, ty, types)));
            if let Some(capacity) = bounded_capacity {
                // The compiler validated the literal's Unicode scalar count against the capacity.
                writer.write(&trap_form::ok_open());
                writer.write("faber::TextusN::<");
                writer.write(&capacity);
                writer.write(">::new(");
                write_rust_string_literal(&decoded, writer);
                writer.write(")");
                writer.write(&trap_form::ok_close(TrapKind::Other(
                    "text literal validation failed",
                )));
            } else {
                write_rust_string_literal(&decoded, writer);
            }
        }
        HirLiteral::Ascii(sym) => {
            let decoded = decoded_ascii_payload(codegen, *sym)?;
            let bounded_capacity = ty
                .and_then(|ty| types.and_then(|types| bounded_ascii_capacity(codegen, ty, types)));
            if let Some(capacity) = bounded_capacity {
                if capacity == "1" {
                    writer.write("faber::Ascii::new(");
                    write_rust_string_literal(&decoded, writer);
                    writer.write(")");
                } else {
                    // The compiler validated the literal against the capacity.
                    writer.write(&trap_form::ok_open());
                    writer.write("faber::AsciiN::<");
                    writer.write(&capacity);
                    writer.write(">::new(");
                    write_rust_string_literal(&decoded, writer);
                    writer.write(")");
                    writer.write(&trap_form::ok_close(TrapKind::Other(
                        "ascii literal validated",
                    )));
                }
            } else {
                writer.write("faber::Ascii::new(");
                write_rust_string_literal(&decoded, writer);
                writer.write(")");
            }
        }
        HirLiteral::Bytes(sym) => {
            writer.write("vec!");
            write_bytes_byte_list(codegen, *sym, writer)?;
        }
        HirLiteral::Regex(pattern, flags) => {
            // WHY: the pattern symbol is the raw regex-body source (ruling
            // d381ae56: the slash literal body is raw, no Faber backslash
            // processing), so the emitted Rust string reproduces it exactly.
            // A `textus ↦ regex` conversion decodes through its own path
            // (`convert::scalar`), not this literal arm.
            let pattern_text = codegen.resolve_symbol(*pattern).to_owned();
            let regex_pattern =
                apply_regex_flags(&pattern_text, flags.map(|f| codegen.resolve_symbol(f)));
            // The runtime constructor traps on a rejected pattern; a constant
            // pattern is validated where it is written, so a failure here is a
            // compiler defect.
            writer.write(&runtime_helper(&REGEX_LITERAL_OR_TRAP));
            writer.write("(");
            write_rust_string_literal(&regex_pattern, writer);
            writer.write(")");
        }
        HirLiteral::JsonValue(value) => {
            writer.write(&trap_form::ok_open());
            writer.write("faber::Json::try_from(");
            write_json_value(codegen, value, writer);
            writer.write(")");
            writer.write(&trap_form::ok_close(TrapKind::Other(
                "compiler-proven JSON literal",
            )));
        }
        HirLiteral::Bool(b) => {
            writer.write(if *b { "true" } else { "false" });
        }
        HirLiteral::Nil => {
            writer.write("None");
        }
    }
    Ok(())
}

/// The decimal width of a literal's target type, if any.
pub(in crate::expr) fn decimal_target_width(
    ty: Option<TypeId>,
    types: Option<&TypeTable>,
) -> Option<NumericWidth> {
    let ty = ty?;
    let types = types?;
    match types.get(ty) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
        _ => None,
    }
}

/// Write the scaled integer carrier for a decimal literal of the given width.
pub(in crate::expr) fn write_decimal_carrier(
    text: &str,
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(text, width) else {
        return Err(decimal_carrier_error(width));
    };
    write_decimal_carrier_value(carrier, width, writer)
}

/// `TOOL`-style emitter error for a decimal literal whose carrier leaves `width`.
fn decimal_carrier_error(width: NumericWidth) -> CodegenError {
    CodegenError {
        message: "decimal literal carrier is outside the declared width".to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "width",
            width.rust_type().to_owned(),
        )],
    }
}

/// Write a scaled decimal carrier with its Rust suffix (`500000000i64`).
fn write_decimal_carrier_value(
    carrier: i64,
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&carrier.to_string());
    writer.write(radix_codegen_shared::decimal::decimal_carrier_rust_type(width).unwrap_or("i64"));
    Ok(())
}

pub(in crate::expr) fn rust_float_literal(
    value: f64,
    ty: Option<TypeId>,
    types: Option<&TypeTable>,
) -> String {
    let width = ty
        .and_then(|ty| types.map(|types| crate::float_cell::bare_view(types, ty)))
        .and_then(|ty| match ty {
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some("f32"),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some("f64"),
            _ => None,
        })
        .unwrap_or("f64");

    if value.is_nan() {
        format!("{width}::NAN")
    } else if value.is_infinite() {
        let sign = if value.is_sign_negative() { "NEG_" } else { "" };
        format!("{width}::{sign}INFINITY")
    } else {
        let rendered = value.to_string();
        if rendered.contains(['.', 'e', 'E']) {
            rendered
        } else {
            format!("{rendered}.0")
        }
    }
}

pub(super) fn generate_assert_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    cond: &HirExpression,
    message: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    emitter.writer.write("if !(");
    emitter.expr(cond)?;
    emitter.writer.write(") { ");
    emitter.writer.write(&trap_form::abort_open());
    if let Some(message) = message {
        emitter.writer.write("format_args!(\"{}\", ");
        emitter.expr(message)?;
        emitter.writer.write(")");
    } else {
        emitter.writer.write(&format!("{ASSERTION_FAILED:?}"));
    }
    emitter.writer.write("); }");
    Ok(())
}

pub(super) fn generate_panic_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write(&trap_form::abort_open());
    // The message is borrowed, as `panic!("{}", x)` borrowed it: a string
    // literal is already a `&str`; a place or call takes `&`; any other
    // operator-shaped value is parenthesized first.
    match &value.kind {
        HirExpressionKind::Literal(HirLiteral::String(_)) => emitter.expr(value)?,
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..) => {
            emitter.writer.write("&");
            emitter.expr(value)?;
        }
        _ => {
            emitter.writer.write("&(");
            emitter.expr(value)?;
            emitter.writer.write(")");
        }
    }
    emitter.writer.write(")");
    Ok(())
}

fn write_throw_err_payload(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    // Mixed caught unions: plan the delivery by the payload's semantic
    // source type and the active channel — identical carrier, direct member
    // (explicit destination constructor) or source subunion (consuming
    // `match`) — before any erased fallback.
    if let Some(err_ty) = emitter.codegen.current_err_ty() {
        let delivery = crate::error_delivery::error_delivery(
            emitter.codegen,
            value.ty,
            Some(err_ty),
            emitter.types,
        )?;
        if !delivery.is_pass_through() {
            let (prefix, suffix) = delivery.wrap();
            emitter.writer.write(&prefix);
            emitter.expr(value)?;
            emitter.writer.write(&suffix);
            return Ok(());
        }
    }
    // U2: a nominal-union channel boxes member payloads into the sealed
    // wrapper through the synthesized `From<Member>` impl; a payload already
    // carrying the wrapper passes through.
    if let Some(err_ty) = emitter.codegen.current_err_ty() {
        if let Type::Union(members) = type_from_id(err_ty, emitter.types)
            && crate::heritage::union_is_nominal(&members, emitter.types)
        {
            let source_is_union = value
                .ty
                .is_some_and(|source| emitter.types.equals(source, err_ty));
            if !source_is_union {
                let wrapper = emitter
                    .codegen
                    .union_wrapper_name_for(&members, emitter.types);
                emitter.writer.write(&wrapper);
                emitter.writer.write("::from(");
                emitter.expr(value)?;
                emitter.writer.write(")");
                return Ok(());
            }
        }
        // U2: an interface channel boxes its trait-object payload
        // (`Result<T, Box<dyn Trait>>`); a payload already carrying the box
        // passes through.
        if crate::types::boxed_dyn_target(emitter.codegen, err_ty, emitter.types).is_some() {
            let already_boxed = value.ty.is_some_and(|source| {
                matches!(
                    emitter.types.get(source),
                    Type::Interface(_) | Type::Struct(_)
                ) && emitter.types.equals(source, err_ty)
            });
            if !already_boxed {
                emitter.writer.write("Box::new(");
                emitter.expr(value)?;
                emitter.writer.write(")");
                return Ok(());
            }
        }
        // A `⇥ unknown` or primitive-union channel is the dynamic value
        // carrier; the payload converts through the runtime's `From` impls
        // instead of reaching `Err(..)` as a bare primitive (rustc E0308). A
        // payload already typed as the channel passes through.
        if type_is_dynamic_value_storage(err_ty, emitter.types) {
            let already_carried = value
                .ty
                .is_some_and(|source| emitter.types.equals(source, err_ty));
            if !already_carried {
                emitter.writer.write(emitter.codegen.value_rust_ident());
                emitter.writer.write("::from(");
                emitter.expr(value)?;
                emitter.writer.write(")");
                return Ok(());
            }
        }
    }
    if !throw_payload_stringifies(emitter.codegen.current_err_ty(), emitter.types) {
        emitter.expr(value)?;
        return Ok(());
    }

    if matches!(
        value.kind,
        HirExpressionKind::Literal(HirLiteral::String(_))
    ) {
        emitter.writer.write("String::from(");
        emitter.expr(value)?;
        emitter.writer.write(")");
    } else {
        emitter.writer.write("format!(\"{}\", ");
        emitter.expr(value)?;
        emitter.writer.write(")");
    }
    Ok(())
}

pub(super) fn generate_throw_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some(label) = emitter.policy.handled_result_label {
        emitter.writer.write("break '");
        emitter.writer.write(label);
        emitter.writer.write(" Err(");
        write_throw_err_payload(emitter, value)?;
        emitter.writer.write(")");
    } else if emitter.policy.permits_question_mark() {
        emitter.writer.write("return Err(");
        write_throw_err_payload(emitter, value)?;
        emitter.writer.write(")");
    } else {
        generate_panic_expr_with_emitter(emitter, value)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "literal_test.rs"]
mod literal_tests;
