//! Literal expression lowering for the Swift backend.
//!
//! Maps Faber literal values to their Swift equivalents:
//! - Integer → bare Swift integer literal
//! - Float → bare Swift double literal
//! - Boolean → `true` / `false`
//! - String → Swift quoted string with escape handling
//! - Nil → `nil`
//! - Ascii → `[UInt8]` byte array literal
//! - Octeti → `[UInt8]([0x01, ...])` (the `list<b8>` byte list)
//! - Regex → `try! Regex.compile("...")` (the `FaberRuntime` carrier)
//!
//! # TARGET CONTRACTS
//!
//! - Integer literals are emitted as plain integer tokens; Swift infers `Int`
//!   by default.
//! - Float literals always include a decimal point so Swift infers `Double`.
//! - String literals use debug-style escaping for double quotes and backslashes.
//! - `nihil` lowers to Swift `nil`.
//! - Ascii string-like payloads are decoded and emitted as `[UInt8]` arrays.
//! - Octeti hex payloads are decoded and emitted as `[UInt8]([...])` array literals.
//! - Regex literals compile through the runtime's `Regex.compile`.

use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral};

use crate::SwiftCodegen;

/// The Swift spelling of a non-finite float: the typed constant, never a bare
/// `.infinity` / `.nan` (ambiguous inside `Double(...)` / `Float(...)`).
pub(super) fn non_finite_spelling(v: f64, swift_float: &str) -> Option<String> {
    if v.is_nan() {
        Some(format!("{swift_float}.nan"))
    } else if v.is_infinite() {
        let sign = if v > 0.0 { "" } else { "-" };
        Some(format!("{sign}{swift_float}.infinity"))
    } else {
        None
    }
}

/// The Swift float type a literal expression is typed as: `Float` for `f32`,
/// `Double` otherwise.
pub(super) fn float_literal_swift_type(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
) -> &'static str {
    let is_f32 = expr.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(ty),
            radix_types::Type::SizedNumeric(
                radix_types::Primitive::Float,
                radix_types::NumericWidth::F32
            )
        )
    });
    if is_f32 { "Float" } else { "Double" }
}

/// Emit a Faber literal as a Swift expression.
///
/// # Errors
///
/// Returns `CodegenError` on unsupported literal forms.
pub fn generate_literal(
    codegen: &SwiftCodegen<'_>,
    literal: &HirLiteral,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match literal {
        HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => writer.write(&v.to_string()),
        HirLiteral::BigInt(_) => {
            return Err(radix_codegen_shared::big_literal_unsupported("swift"));
        }
        HirLiteral::Infinity => writer.write("Double.infinity"),
        HirLiteral::NaN => writer.write("Double.nan"),
        // decimal-widths D1: text-carrying decimals emit via the f64 path.
        HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => {
            if let Some(spelling) = non_finite_spelling(*v, "Double") {
                // A bare `.infinity` is ambiguous inside a conversion
                // initializer; the typed constant is not.
                writer.write(&spelling);
            } else {
                let s = v.to_string();
                // Ensure float literals include a decimal point so Swift
                // infers `Double` rather than some integer type.
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    writer.write(&s);
                    writer.write(".0");
                } else {
                    writer.write(&s);
                }
            }
        }
        HirLiteral::Bool(v) => writer.write(if *v { "true" } else { "false" }),
        HirLiteral::String(sym) => {
            // The lexer keeps a literal's source escapes verbatim, so decode
            // them first: re-escaping the raw payload would write `\n` and
            // `\\` as two characters each.
            let decoded = radix_codegen_shared::unescape_faber_text(codegen.resolve_symbol(*sym));
            writer.write(&escape_swift_string(&decoded));
        }
        HirLiteral::Nil => writer.write("nil"),

        HirLiteral::Ascii(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            let decoded = radix_lexer::ascii_literal::decode_ascii_literal(raw).map_err(|err| {
                CodegenError {
                    message: format!("invalid ascii literal reached Swift codegen: {err:?}"),
                    args: ascii_error_args(&err),
                }
            })?;
            write_ascii_byte_array(&decoded, writer);
        }

        HirLiteral::Bytes(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            let bytes =
                radix_lexer::byte_literal::decode_hex_bytes(raw).map_err(|err| CodegenError {
                    message: format!("invalid octeti literal reached Swift codegen: {err:?}"),
                    args: octeti_error_args(&err),
                })?;
            write_octeti_data_literal(&bytes, writer);
        }

        // ── Regex literal → compiled `Regex.Regex` ──
        // The pattern (with its inline flags) is compiled by the runtime's
        // `Regex.compile`; a literal is validated before codegen, so a
        // rejection here is a compiler defect and aborts (`try!`).
        HirLiteral::Regex(pattern, flags) => {
            // WHY: the pattern symbol is the raw regex-body source (ruling
            // d381ae56: the slash literal body is raw, no Faber backslash
            // processing), so it is escaped once for the Swift string literal,
            // not decoded as a `text` payload.
            let pattern_str = codegen.resolve_symbol(*pattern);
            let mut full_pattern = String::with_capacity(pattern_str.len() + 8);
            if let Some(flags) = flags {
                let flags_str = codegen.resolve_symbol(*flags);
                if !flags_str.is_empty() {
                    full_pattern.push_str("(?");
                    full_pattern.push_str(flags_str);
                    full_pattern.push(')');
                }
            }
            full_pattern.push_str(pattern_str);
            writer.write("try! ");
            writer.write(&crate::types::runtime_spelling(
                &radix_codegen_shared::runtime_api::REGEX_COMPILE,
            )?);
            writer.write("(");
            writer.write(&escape_swift_string(&full_pattern));
            writer.write(")");
        }

        // JSON literals are routed through the contextual type in
        // `generate_slot_expr_primary`: maps use a native dictionary while
        // object-root `json` values use the ordered FaberJSON carrier.
        HirLiteral::JsonValue(_) => {
            return Err(CodegenError::not_yet(
                "JSON literal requires a supported contextual type in Swift".to_owned(),
                vec![],
            ));
        }
    }
    Ok(())
}

/// Emit a Faber string template (`scriptum`) as a Swift interpolated string.
///
/// Faber templates use `§"text {expr} more"` syntax. The HIR represents this
/// as `Scriptum(template_symbol, args)` where `template_symbol` is the
/// template with `§` placeholders. Optional positional indices after `§`
/// (e.g. `§1`, `§0`) select the corresponding argument by position (F-100).
/// A repeated numbered hole (`"§0, §0"`) evaluates its argument once: a
/// non-plain argument is bound to a closure local and reused (ruling
/// 2026-10-13, "one value serves all").
///
/// # Errors
///
/// Returns `CodegenError` when an argument expression cannot be lowered.
pub fn generate_scriptum_expr(
    codegen: &SwiftCodegen<'_>,
    template: radix_lexer::Symbol,
    args: &[HirExpression],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let template_str = codegen.resolve_symbol(template);

    // Pre-render each referenced slot so we can detect multi-line Swift
    // expressions before emitting the string literal. Swift forbids unescaped
    // newlines inside single-line `"\(...)"` interpolations, and repeated holes
    // on computed arguments must evaluate only once (ruling 2026-10-13).
    let slot_uses = scriptum_slot_use_counts(template_str, args.len());
    let mut rendered_slots: Vec<Option<String>> = vec![None; args.len()];
    for (index, &uses) in slot_uses.iter().enumerate() {
        if uses > 0 {
            let mut slot_writer = CodeWriter::new();
            write_interpolated_slot_expr(codegen, &args[index], &mut slot_writer)?;
            rendered_slots[index] = Some(slot_writer.finish());
        }
    }

    // When any slot must hoist (repeated computed arg or multi-line Swift),
    // hoist every referenced non-literal in argument-list order. Hoisting only
    // a list-order prefix and leaving later slots inline would mix list-order
    // prefix evaluation with template-order tails on permuted numbered holes
    // (e.g. `"§2 §1 §0"(a, b, multiline_c)`), matching neither MIR list order
    // nor pure template order.
    let mut needs_hoist = vec![false; args.len()];
    let mut any_required_hoist = false;
    for index in 0..args.len() {
        let Some(rendered) = rendered_slots[index].as_deref() else {
            continue;
        };
        // A path is otherwise plain, but a cursor's display walks it with
        // `Array`, and the Swift generator's `makeIterator` returns itself.
        // Repeating that walk consumes the cursor, so cache the rendered
        // slot even when the operand is only a path.
        let repeated = slot_uses[index] >= 2
            && (!is_plain_slot_arg(&args[index]) || is_cursor_display_slot(codegen, &args[index]));
        let multiline = rendered.contains(['\n', '\r']);
        if repeated || multiline {
            needs_hoist[index] = true;
            any_required_hoist = true;
        }
    }
    if any_required_hoist {
        for index in 0..args.len() {
            if rendered_slots[index].is_some()
                && !matches!(args[index].kind, HirExpressionKind::Literal(_))
            {
                needs_hoist[index] = true;
            }
        }
    }
    let hoisted: Vec<usize> = needs_hoist
        .iter()
        .enumerate()
        .filter_map(|(index, &flag)| flag.then_some(index))
        .collect();

    if hoisted.is_empty() {
        write_scriptum_template(template_str, &rendered_slots, &needs_hoist, writer);
    } else {
        let mut body_writer = CodeWriter::new();
        for &index in &hoisted {
            let rendered = rendered_slots[index].as_deref().unwrap_or_default();
            body_writer.write(&format!("let faberSlot{index} = {rendered}\n"));
        }
        body_writer.write("return ");
        write_scriptum_template(
            template_str,
            &rendered_slots,
            &needs_hoist,
            &mut body_writer,
        );
        let body = body_writer.finish();
        let (has_try, has_await) = super::collection::swift_expr_escaping_effects(&body);
        let needs_outer_parens = has_try || has_await;
        if needs_outer_parens {
            writer.write("(");
        }
        if has_try {
            writer.write("try ");
        }
        if has_await {
            writer.write("await ");
        }
        let async_kw = if has_await { " async" } else { "" };
        let throws_kw = if has_try { " throws" } else { "" };
        writer.write(&format!(
            "({{ (){async_kw}{throws_kw} -> String in\n{body}\n}})()"
        ));
        if needs_outer_parens {
            writer.write(")");
        }
    }
    Ok(())
}

fn write_scriptum_template(
    template_str: &str,
    rendered_slots: &[Option<String>],
    needs_hoist: &[bool],
    writer: &mut CodeWriter,
) {
    let mut arg_index: usize = 0;
    writer.write("\"");
    let mut chars = template_str.chars().peekable();
    let mut literal = String::new();
    while let Some(ch) = chars.next() {
        if ch != '§' {
            literal.push(ch);
            continue;
        }
        // Decode literal fragments after finding the holes. A Unicode escape
        // spelling § is data, not an additional interpolation point.
        write_scriptum_fragment(&literal, writer);
        literal.clear();
        let (effective_index, pos_str) =
            resolve_slot_index(&mut chars, &mut arg_index, rendered_slots.len());
        if effective_index < rendered_slots.len() {
            if needs_hoist[effective_index] {
                writer.write(&format!("\\(faberSlot{effective_index})"));
            } else {
                writer.write("\\(");
                writer.write(
                    rendered_slots[effective_index]
                        .as_deref()
                        .unwrap_or_default(),
                );
                writer.write(")");
            }
        } else {
            writer.write("§");
            writer.write(&pos_str);
        }
    }
    write_scriptum_fragment(&literal, writer);
    // WHY: an explicit index may leave an arg unreferenced (`"§0 §0 §0"(a,
    // b, c)`), and the runner and Rust print only the referenced slots, so
    // the walker appends nothing.
    writer.write("\"");
}

fn write_scriptum_fragment(raw: &str, writer: &mut CodeWriter) {
    let quoted = escape_swift_string(&radix_codegen_shared::unescape_faber_text(raw));
    writer.write(&quoted[1..quoted.len() - 1]);
}

/// Whether a slot's display consumes a cursor. `Array` on a Swift generator
/// drains it because `makeIterator` returns `self`, so a repeated hole must
/// reuse one rendered string.
fn is_cursor_display_slot(codegen: &SwiftCodegen<'_>, arg: &HirExpression) -> bool {
    arg.ty
        .is_some_and(|ty| super::cursor_element_type(codegen, ty).is_some())
}

/// Whether a `§` slot argument is safe to re-evaluate: a literal or a path
/// carries no effects and no computation, so repeated holes stay inline.
/// A cursor path is not safe; [`is_cursor_display_slot`] forces a hoist.
fn is_plain_slot_arg(arg: &HirExpression) -> bool {
    matches!(
        arg.kind,
        HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
    )
}

/// Resolve one `§` placeholder's effective argument index, consuming its
/// optional ASCII digits (returned as the literal text for an unmatched
/// marker). Mirrors the emitter walker exactly: an explicit decimal index
/// wins and leaves the sequential cursor alone, otherwise the sequential
/// cursor is used and advances past each in-range plain slot.
fn resolve_slot_index(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    arg_index: &mut usize,
    arg_len: usize,
) -> (usize, String) {
    let mut pos_str = String::new();
    while let Some(digit) = chars.next_if(char::is_ascii_digit) {
        pos_str.push(digit);
    }

    let explicit = pos_str.parse::<usize>().ok();
    let effective_index = explicit.unwrap_or(*arg_index);
    // Plain holes count from 0 in their own order and ignore numbered holes,
    // so only a plain hole advances the cursor.
    if explicit.is_none() && effective_index < arg_len {
        *arg_index = effective_index + 1;
    }
    (effective_index, pos_str)
}

/// Count how many times each argument index is referenced by `template`,
/// using the same [`resolve_slot_index`] resolution as the emitter walk. An
/// index past `arg_len` is literal `§` text and counts as no use.
fn scriptum_slot_use_counts(template: &str, arg_len: usize) -> Vec<usize> {
    let mut counts = vec![0usize; arg_len];
    let mut arg_index = 0usize;
    let mut chars = template.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '§' {
            let (effective_index, _) = resolve_slot_index(&mut chars, &mut arg_index, arg_len);
            if effective_index < arg_len {
                counts[effective_index] += 1;
            }
        }
    }
    counts
}

/// One `§` slot's argument expression: a bool prints the locale's tokens, not
/// Swift's `true` / `false`; everything else takes the display route.
fn write_interpolated_slot_expr(
    codegen: &SwiftCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let is_bool = arg.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(super::peel_transparent_type(codegen, ty)),
            radix_types::Type::Primitive(radix_types::Primitive::Bool)
        )
    });
    if is_bool {
        writer.write("(");
        super::generate_expr(codegen, arg, writer)?;
        let tokens = codegen.display_tokens();
        writer.write(&format!(" ? \"{}\" : \"{}\")", tokens.true_, tokens.false_));
    } else {
        generate_interpolated_arg(codegen, arg, writer)?;
    }
    Ok(())
}

/// An interpolated argument; a computed integer root prints its exact value,
/// not the root narrowed to its range-rule type.
fn generate_interpolated_arg(
    codegen: &SwiftCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if super::inf::is_inf_expr(codegen, arg) {
        super::generate_expr(codegen, arg, writer)?;
        writer.write(".description");
        return Ok(());
    }
    if super::decimal::is_decimal(codegen, arg) {
        return super::decimal::write_display(codegen, arg, writer);
    }
    if let Some(product) = super::reduction::printed_product(codegen, arg) {
        super::reduction::generate_printed_product(codegen, &product, writer)?;
        writer.write(".description");
        return Ok(());
    }
    if super::exact::is_exact_node(codegen, arg) {
        if super::exact::is_magnus_exact_operand(codegen, arg) {
            return super::exact::generate_magnus_exact_operand(codegen, arg, writer);
        }
        return super::exact::generate_exact_operand(codegen, arg, writer);
    }
    if super::is_ascii_carrier(codegen, arg) {
        // An `ascii` / `ascii<N>` value is a `[UInt8]`: interpolate its text,
        // never the array.
        writer.write("String(decoding: ");
        super::generate_expr(codegen, arg, writer)?;
        writer.write(", as: UTF8.self)");
        return Ok(());
    }
    if arg
        .ty
        .and_then(|ty| crate::types::record_description_method_for_type(codegen, ty))
        .is_some()
        || (arg
            .ty
            .is_some_and(|ty| matches!(codegen.types.get(ty), radix_types::Type::Param(_)))
            && codegen.has_description_field_record())
    {
        return super::write_string_describing(codegen, arg, writer);
    }
    if super::shows_through_scribe_value(codegen, arg) {
        // An option or a list shows exactly as `print` shows it: `nihil` when
        // absent, the bare value when present (not Swift's `Optional(4)`),
        // and list members through the member show.
        return super::write_scribe_arg_value(codegen, arg, writer, false);
    }
    super::generate_expr(codegen, arg, writer)
}

/// Structured identity of a lexer ascii-literal decode failure: the canonical
/// radix-lexer variant name, plus the offending character when it carries one.
fn ascii_error_args(err: &radix_lexer::ascii_literal::AsciiLiteralError) -> Vec<DiagnosticArg> {
    use radix_lexer::ascii_literal::AsciiLiteralError;
    let mut args = vec![DiagnosticArg::new("issue", "swift_ascii_literal_invalid")];
    match err {
        AsciiLiteralError::InvalidEscape => {
            args.push(DiagnosticArg::new("lexer_variant", "InvalidEscape"));
        }
        AsciiLiteralError::NonAsciiScalar(ch) => {
            args.push(DiagnosticArg::new("lexer_variant", "NonAsciiScalar"));
            args.push(DiagnosticArg::new("character", ch.to_string()));
        }
        AsciiLiteralError::UnescapedControl(ch) => {
            args.push(DiagnosticArg::new("lexer_variant", "UnescapedControl"));
            args.push(DiagnosticArg::new("character", ch.to_string()));
        }
    }
    args
}

/// Structured identity of a lexer bytes-literal decode failure (see
/// [`ascii_error_args`]).
fn octeti_error_args(err: &radix_lexer::byte_literal::OctetiLiteralError) -> Vec<DiagnosticArg> {
    use radix_lexer::byte_literal::OctetiLiteralError;
    let mut args = vec![DiagnosticArg::new("issue", "swift_octeti_literal_invalid")];
    match err {
        OctetiLiteralError::InvalidCharacter(ch) => {
            args.push(DiagnosticArg::new("lexer_variant", "InvalidCharacter"));
            args.push(DiagnosticArg::new("character", ch.to_string()));
        }
        OctetiLiteralError::OddDigitCount => {
            args.push(DiagnosticArg::new("lexer_variant", "OddDigitCount"));
        }
    }
    args
}

/// Emit an ascii string as a `[UInt8]` array literal: `[0x41, 0x42, ...]`.
fn write_ascii_byte_array(decoded: &str, writer: &mut CodeWriter) {
    writer.write("[");
    for (i, byte) in decoded.bytes().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        writer.write(&format!("0x{byte:02X}"));
    }
    writer.write("]");
}

/// Emit a byte slice as a `[UInt8]([0x01, 0x02, ...])` literal: the bytes
/// word is `list<b8>`, whose Swift carrier is `[UInt8]`, never `Data`.
fn write_octeti_data_literal(bytes: &[u8], writer: &mut CodeWriter) {
    writer.write("[UInt8]([");
    for (i, byte) in bytes.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        writer.write(&format!("0x{byte:02X}"));
    }
    writer.write("])");
}

/// Escape a Faber source string for a Swift string literal token.
///
/// Swift string literals use `"` delimiters. We escape:
/// - `"` → `\"`
/// - `\` → `\\`
/// - Newline → `\n`
/// - Tab → `\t`
/// - Carriage return → `\r`
/// - Null → `\0`
pub(crate) fn escape_swift_string(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\0' => out.push_str("\\0"),
            ch if (ch as u32) < 0x20 || ch == '\x7F' => {
                out.push_str(&format!("\\u{{{:04X}}}", ch as u32));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Emit an object-root JSON literal as an ordered `FaberJSON` value.
///
/// Nested arrays and objects are retained as JSON values; the carrier's
/// description serializes them with JSON quoting and source member order.
pub(super) fn generate_json_document_literal(
    codegen: &SwiftCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_syntax::JsonValue;
    let JsonValue::Object(members) = value else {
        return Err(CodegenError {
            message: "only JSON objects can initialize a json value in Swift".to_owned(),
            args: vec![],
        });
    };
    writer.write("FaberJSON(members: ");
    write_json_members(codegen, members, writer);
    writer.write(")");
    Ok(())
}

fn write_json_members(
    codegen: &SwiftCodegen<'_>,
    members: &[radix_syntax::JsonMember],
    writer: &mut CodeWriter,
) {
    writer.write("[");
    for (index, member) in members.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        let key = radix_codegen_shared::unescape_faber_text(codegen.resolve_symbol(member.key));
        writer.write("(");
        writer.write(&escape_swift_string(&key));
        writer.write(", ");
        write_json_value(codegen, &member.value, writer);
        writer.write(")");
    }
    writer.write("]");
}

fn write_json_value(
    codegen: &SwiftCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) {
    use radix_syntax::JsonValue;
    match value {
        JsonValue::Object(members) => {
            writer.write(".object(");
            write_json_members(codegen, members, writer);
            writer.write(")");
        }
        JsonValue::Array(elements) => {
            writer.write(".array([");
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                write_json_value(codegen, element, writer);
            }
            writer.write("])");
        }
        JsonValue::String(symbol) => {
            let text = radix_codegen_shared::unescape_faber_text(codegen.resolve_symbol(*symbol));
            writer.write(".string(");
            writer.write(&escape_swift_string(&text));
            writer.write(")");
        }
        JsonValue::Int(number) => {
            writer.write(&format!(".number(\"{number}\")"));
        }
        JsonValue::Float(number) => {
            let mut text = number.to_string();
            if !text.contains(['.', 'e', 'E']) {
                text.push_str(".0");
            }
            writer.write(".number(");
            writer.write(&escape_swift_string(&text));
            writer.write(")");
        }
        JsonValue::Bool(value) => writer.write(&format!(".bool({value})")),
        JsonValue::Null => writer.write(".null"),
    }
}

/// Emit a JSON object literal ascribed to `map<K, V>` as a Swift dictionary
/// literal (`["a": 1]`, `[:]` when empty).
///
/// Only scalar members are supported; a nested object or array stays an error
/// rather than emitting Swift that does not compile.
pub(super) fn generate_json_map_literal(
    codegen: &SwiftCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_syntax::JsonValue;
    let unsupported = |message: &str| CodegenError {
        message: message.to_owned(),
        args: vec![],
    };
    let not_yet = |message: &str| CodegenError::not_yet(message.to_owned(), vec![]);
    let JsonValue::Object(members) = value else {
        return Err(unsupported(
            "only JSON objects can ascribe to a map literal in Swift",
        ));
    };
    if members.is_empty() {
        writer.write("[:]");
        return Ok(());
    }
    writer.write("[");
    for (idx, member) in members.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let key = radix_codegen_shared::unescape_faber_text(codegen.resolve_symbol(member.key));
        writer.write(&escape_swift_string(&key));
        writer.write(": ");
        match &member.value {
            JsonValue::String(sym) => {
                let text = radix_codegen_shared::unescape_faber_text(codegen.resolve_symbol(*sym));
                writer.write(&escape_swift_string(&text));
            }
            JsonValue::Int(n) => writer.write(&n.to_string()),
            JsonValue::Float(f) => {
                let mut text = f.to_string();
                if !text.contains(['.', 'e', 'E']) {
                    text.push_str(".0");
                }
                writer.write(&text);
            }
            JsonValue::Bool(b) => writer.write(if *b { "true" } else { "false" }),
            JsonValue::Null => writer.write("nil"),
            JsonValue::Object(_) | JsonValue::Array(_) => {
                return Err(not_yet(
                    "nested JSON members of a map literal are not yet supported for Swift",
                ));
            }
        }
    }
    writer.write("]");
    Ok(())
}

/// The decimal literal text and width for a literal expression, if its target
/// type is decimal (decimal-widths D5).
pub(super) fn decimal_literal_payload(
    expr: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> Option<(radix_lexer::Symbol, radix_types::NumericWidth)> {
    radix_codegen_shared::decimal::decimal_literal_payload(expr, codegen.types)
}

/// A written integer constant landing in a decimal slot. A synthesized literal
/// has no source span and is already a stored carrier; only a written one joins
/// by exact value.
pub(super) fn written_decimal_int_literal(
    expr: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> Option<u64> {
    if expr.span.start >= expr.span.end {
        return None;
    }
    radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types)?;
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        HirExpressionKind::Conversion {
            source,
            params,
            route: None,
            ..
        } if params.is_empty() => written_decimal_int_literal(source, codegen),
        _ => None,
    }
}

/// The scaled carrier of a written integer constant in a decimal slot: `5` in a
/// `d64` slot is `500000000`, so it stores and prints `5`.
pub(super) fn decimal_int_literal_carrier(
    value: u64,
    width: radix_types::NumericWidth,
) -> Result<i64, CodegenError> {
    radix_codegen_shared::decimal::decimal_scale_factor(width)
        .and_then(|scale| i128::from(value).checked_mul(scale))
        .and_then(|carrier| i64::try_from(carrier).ok())
        .ok_or_else(|| CodegenError {
            message: "decimal literal carrier is outside the declared width".to_owned(),
            args: Vec::new(),
        })
}

/// Emit a decimal-typed literal as the scaled carrier constant (`Int64` for d64).
pub(super) fn generate_decimal_literal_swift(
    codegen: &SwiftCodegen<'_>,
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
    // Swift has no integer-literal type suffix; the explicit constructor
    // carries the width without relying on contextual inference.
    writer.write("Int64");
    writer.write("(");
    writer.write(&carrier.to_string());
    writer.write(")");
    Ok(())
}

#[cfg(test)]
#[path = "literal_test.rs"]
mod tests;
