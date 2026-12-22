// TypeScript expression literal helpers.

fn write_regex_conversion_source(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Literal(HirLiteral::Regex(pattern, flags)) = &source.kind {
        let flag_text = flags.map(|flags| codegen.resolve_symbol(flags));
        // WHY: the pattern symbol is the raw slash body (ruling d381ae56), so it
        // is escaped once for a TypeScript string literal and never decoded as a
        // text payload.
        writer.write(&ts_string_literal(&regex_pattern_with_flags(
            codegen.resolve_symbol(*pattern),
            flag_text,
        )));
        return Ok(());
    }

    match source.ty.map(|ty| codegen.types.get(ty)) {
        Some(Type::Primitive(Primitive::Ascii)) => {
            writer.write("String(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        _ => generate_expr(codegen, source, writer)?,
    }
    Ok(())
}

/// The slash literal's flags as the dialect's inline prefix (`(?i)pattern`):
/// the dialect has no flag argument, and only `i m s x` exist in it.
fn regex_pattern_with_flags(pattern: &str, flags: Option<&str>) -> String {
    let mapped: String = flags
        .unwrap_or_default()
        .chars()
        .filter(|flag| matches!(flag, 'i' | 'm' | 's' | 'x'))
        .collect();
    if mapped.is_empty() {
        pattern.to_owned()
    } else {
        format!("(?{mapped}){pattern}")
    }
}

pub(super) fn ts_float_literal(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        }
    } else {
        value.to_string()
    }
}

/// Emit a decimal-typed literal as the scaled carrier constant (`bigint` for d64) (decimal-widths D5).
fn write_decimal_literal_ts(
    codegen: &TsCodegen<'_>,
    text: radix_lexer::Symbol,
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let text = codegen.resolve_symbol(text);
    let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(text, width) else {
        return Err(CodegenError {
            message: "decimal literal carrier is outside the declared width".to_owned(),
            args: Vec::new(),
        });
    };
    if width == NumericWidth::D64 {
        writer.write(&format!("{carrier}n"));
    } else {
        writer.write(&carrier.to_string());
    }
    Ok(())
}

fn write_literal(
    codegen: &TsCodegen<'_>,
    literal: &HirLiteral,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match literal {
        HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => writer.write(&v.to_string()),
        // A literal beyond `u64` can only type as `inf` (ruling 34): a
        // `bigint` literal.
        HirLiteral::BigInt(digits) => writer.write(&format!("{digits}n")),
        HirLiteral::Infinity => writer.write(&ts_float_literal(f64::INFINITY)),
        HirLiteral::NaN => writer.write(&ts_float_literal(f64::NAN)),
        // decimal-widths D1: text-carrying decimals emit via the f64 path.
        HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => {
            writer.write(&ts_float_literal(*v));
        }
        HirLiteral::String(sym) => writer.write(&ts_text_literal(codegen.resolve_symbol(*sym))),
        HirLiteral::Regex(pattern, flags) => {
            // A constant pattern is validated where it is written; the
            // runtime constructor is the same failable one `↦ regex` calls.
            writer.write(&types::runtime_helper(&REGEX_REGEX)?);
            writer.write(".from(");
            // WHY: the pattern symbol is the raw slash body (ruling d381ae56);
            // escape it once for a TypeScript string literal, never decode it as
            // a text payload.
            writer.write(&ts_string_literal(&regex_pattern_with_flags(
                codegen.resolve_symbol(*pattern),
                flags.map(|flags| codegen.resolve_symbol(flags)),
            )));
            writer.write(")");
        }
        HirLiteral::Bool(v) => writer.write(if *v { "true" } else { "false" }),
        HirLiteral::Ascii(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            let decoded = radix_lexer::ascii_literal::decode_ascii_literal(raw).map_err(|err| {
                CodegenError {
                    message: format!("ascii literal failed codegen validation: {err:?}"),
                    args: Vec::new(),
                }
            })?;
            writer.write(&format!("{decoded:?}"));
        }
        HirLiteral::Bytes(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            let bytes = radix_lexer::byte_literal::decode_hex_bytes(raw).map_err(|err| {
                CodegenError {
                    message: format!("list<b8> literal failed codegen validation: {err:?}"),
                    args: Vec::new(),
                }
            })?;
            writer.write("[");
            for (idx, byte) in bytes.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(&format!("0x{byte:02x}"));
            }
            writer.write("]");
        }
        HirLiteral::JsonValue(value) => write_json_value_literal(codegen, value, writer),
        HirLiteral::Nil => writer.write("null"),
    }
    Ok(())
}

fn write_json_value_literal(
    codegen: &TsCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) {
    use radix_syntax::JsonValue;
    match value {
        JsonValue::Object(members) => {
            writer.write("({ ");
            for (idx, member) in members.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(&ts_text_literal(codegen.resolve_symbol(member.key)));
                writer.write(": ");
                write_json_value_literal(codegen, &member.value, writer);
            }
            writer.write(" })");
        }
        JsonValue::Array(elements) => {
            writer.write("[");
            for (idx, element) in elements.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                write_json_value_literal(codegen, element, writer);
            }
            writer.write("]");
        }
        JsonValue::String(sym) => writer.write(&ts_text_literal(codegen.resolve_symbol(*sym))),
        JsonValue::Int(n) => writer.write(&n.to_string()),
        JsonValue::Float(n) => writer.write(&n.to_string()),
        JsonValue::Bool(b) => writer.write(if *b { "true" } else { "false" }),
        JsonValue::Null => writer.write("null"),
    }
}

fn write_json_map_literal(
    codegen: &TsCodegen<'_>,
    key_ty: TypeId,
    value_ty: TypeId,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let radix_syntax::JsonValue::Object(members) = value else {
        return Err(CodegenError {
            message: "only JSON objects can ascribe to tabula<K,V>".to_owned(),
            args: Vec::new(),
        });
    };

    writer.write("new Map<");
    writer.write(&types::type_to_ts(codegen, key_ty)?);
    writer.write(", ");
    writer.write(&types::type_to_ts(codegen, value_ty)?);
    writer.write(">([");
    for (idx, member) in members.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write("[");
        writer.write(&ts_text_literal(codegen.resolve_symbol(member.key)));
        writer.write(", ");
        write_json_value_literal(codegen, &member.value, writer);
        writer.write("]");
    }
    writer.write("])");
    Ok(())
}
