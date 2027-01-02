//! Literal payloads and object-field punctuation for HIR-to-Faber source emission.
//!
//! Expression and pattern writers supply HIR literals, the module's interner and name table,
//! and an output keyword surface; these helpers append text to a `CodeWriter`. Genus fields
//! use `←`, JSON-style fields use `:`, and compile-time JSON keeps JSON keywords rather than
//! localizing them. Expression grouping belongs to `expr`, not this module.
//!
//! Interned strings retain source escapes, not decoded runtime text. Quoting does not rebuild
//! escapes or validate payloads; text delimiters are chosen by a backslash-aware scan, since
//! HIR does not retain their authored kind. Authored float text is preferred to an `f64`
//! re-spelling to avoid changing decimal precision. These helpers return no diagnostics and
//! perform no I/O, including for `insere`: they print its path without reading the file.
//! Module-level rejection and final error handling live in `module::FaberCodegen::generate`.

use crate::state::ExprWitnessFlags;
use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirLiteral, HirObjectField, HirObjectKey,
};
use radix_lexer::string_literal::{
    decode_textus_literal, encode_textus_literal, guillemet_raw_safe,
};
use radix_lexer::{Symbol, TokenKind};
use radix_types::Primitive;

/// Key/value separator for genus vs JSON object-field spellings.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectFieldStyle {
    /// Genus/record construction: `field ← value` (or `field ↤ value`).
    Genus,
    /// JSON value / tabula ascribes: `"key": value`.
    Json,
}

impl ObjectFieldStyle {
    /// Keep separator spacing centralized so genus and JSON field forms cannot drift.
    fn value_separator(self) -> &'static str {
        match self {
            Self::Genus => " ← ",
            Self::Json => ": ",
        }
    }
}

/// Whether a raw `text` payload cannot be re-lexed inside `"..."`.
///
/// The interned payload keeps escapes as written, so the scan is backslash
/// aware: a backslash consumes the following character, which makes `\"` an
/// escaped quote rather than a terminator. Quotes fail on an unescaped `"`, on
/// a line break, and on `\»`, which is a valid guillemet escape rather than a
/// quote one.
/// The `↵` glyph as text, for spelling a line break inside a one-line block.
const NEWLINE_GLYPH_STR: &str = "\u{21B5}";

/// Whether a literal reads as a `«…»` block: a raw `"` outside an escape, a raw
/// line break, or the retired `\»` escape.
fn text_needs_guillemets(text: &str) -> bool {
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                chars.next();
            }
            '"' | '\n' | '\r' => return true,
            _ => {}
        }
    }
    false
}

impl super::FaberCodegen<'_> {
    /// Append one genus/struct field using `←` for an explicit value.
    ///
    /// Identifier and string keys are printed bare; computed keys keep brackets and spread
    /// keys delegate to the expression writer. `value == None` omits the separator and value.
    /// Symbols and expression IDs must belong to this generator's analyzed module.
    pub(super) fn write_genus_field(
        &self,
        field: &HirObjectField,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_object_field(field, ObjectFieldStyle::Genus, names, surface, writer);
    }

    /// Append one JSON-style value/tabula field, quoting named keys and using `:` for values.
    ///
    /// Computed keys retain brackets; spread keys have no separate value slot. A missing value
    /// prints only the key, without validating whether that field shape is legal here.
    pub(super) fn write_json_field(
        &self,
        field: &HirObjectField,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_object_field(field, ObjectFieldStyle::Json, names, surface, writer);
    }

    /// Share key handling while keeping the enclosing constructor's separator policy explicit.
    ///
    /// Spread owns its expression in the key and ignores `field.value`; other keys delegate
    /// the optional value slot. No key escaping or field-shape validation is performed here.
    fn write_object_field(
        &self,
        field: &HirObjectField,
        style: ObjectFieldStyle,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match &field.key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                match style {
                    ObjectFieldStyle::Genus => {
                        writer.write(&self.symbol_to_string(*name));
                    }
                    ObjectFieldStyle::Json => {
                        self.write_quoted_symbol(*name, writer);
                    }
                }
                self.write_object_field_value(field, style, names, surface, writer);
            }
            HirObjectKey::Computed(expr) => {
                writer.write("[");
                self.write_expr(expr, names, surface, writer);
                writer.write("]");
                self.write_object_field_value(field, style, names, surface, writer);
            }
            HirObjectKey::Spread(expr) => {
                writer.write(surface.keyword(TokenKind::Sparge));
                writer.write(" ");
                self.write_expr(expr, names, surface, writer);
            }
        }
    }

    /// Append a separator only with an explicit value, preserving key-only shorthand fields.
    fn write_object_field_value(
        &self,
        field: &HirObjectField,
        style: ObjectFieldStyle,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(value) = &field.value {
            if style == ObjectFieldStyle::Genus {
                self.write_runtime_field_value(value, names, surface, writer);
            } else {
                writer.write(style.value_separator());
                self.write_expr(value, names, surface, writer);
            }
        }
    }

    /// Emit the separator and value of one runtime construction field
    /// (`← value` or `↤ source [via hint] [⊥ recovery]`).
    pub(super) fn write_runtime_field_value(
        &self,
        value: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let authored_conversion_assign = self
            .presentation
            .expr_surface
            .has_flag(value.id, ExprWitnessFlags::FIELD_CONVERSION_ASSIGN);
        if let HirExpressionKind::Conversion {
            implicit: None,
            source,
            params,
            recovery,
            route,
            ..
        } = &value.kind
            && !self.is_direct_return_route_conversion(value.id, source, params)
            && (authored_conversion_assign
                || (!self.format_style.is_preserve()
                    && self.can_collapse_conversion_assign(
                        value.id,
                        source,
                        params,
                        route.as_ref(),
                    )))
        {
            writer.write(" ↤ ");
            self.write_conversion_assign_source(
                source,
                params,
                recovery.is_some(),
                names,
                surface,
                writer,
            );
            self.write_conversion_assign_via(params, surface, writer);
            if let Some(recovery) = recovery {
                writer.write(" ⊥ ");
                self.write_expr_prec(recovery, 11, names, surface, writer);
            }
            return;
        }
        let mut authored = value;
        loop {
            match &authored.kind {
                HirExpressionKind::Conversion {
                    implicit: Some(_),
                    source,
                    ..
                } => authored = source,
                HirExpressionKind::Widen { operand, .. } => authored = operand,
                _ => break,
            }
        }
        if self
            .presentation
            .expr_surface
            .has_flag(authored.id, ExprWitnessFlags::FIELD_EQUALS)
        {
            writer.write(" = ");
        } else {
            writer.write(" ← ");
        }
        self.write_expr(value, names, surface, writer);
    }

    /// Append one HIR literal using source-level Faber keywords and sigils.
    ///
    /// Payload symbols must resolve in this generator's interner. Non-NaN `FloatText` keeps
    /// its authored digits; NaN uses the output surface's keyword. Regex flags are ignored:
    /// ordinary source lowering supplies `None` in that HIR slot. This is spelling, not
    /// literal validation, and malformed hand-built payloads are not diagnosed here.
    pub(super) fn write_literal(
        &self,
        lit: &HirLiteral,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match lit {
            HirLiteral::Int(value) => writer.write(&value.to_string()),
            // Pattern-retained non-plain spelling (`0x…`, `0b…`, `0o…`, `_`).
            // Validate against the numeric magnitude so a stale witness cannot
            // print a different value than the HIR carries.
            HirLiteral::IntText { value, text } => {
                let spelling = self.interner.resolve(*text);
                if Self::parse_authored_u64(spelling) == Some(*value) {
                    writer.write(spelling);
                } else {
                    writer.write(&value.to_string());
                }
            }
            // The exact value as canonical decimal digits.
            HirLiteral::BigInt(digits) => writer.write(digits),
            HirLiteral::Infinity => writer.write("∞"),
            HirLiteral::NaN => writer.write("NaN"),
            // Authored digit text is what typing reads for decimal widths,
            // so re-emit it verbatim; an f64 re-spelling could round
            // a `decimal` literal or rewrite `1e-5` as `0.00001`.
            HirLiteral::FloatText { value, text, .. } if !value.is_nan() => {
                writer.write(self.interner.resolve(*text));
            }
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                if value.is_nan() {
                    writer.write("NaN");
                } else {
                    writer.write(&self.format_float_literal(*value));
                }
            }
            HirLiteral::String(sym) => self.write_text_literal(*sym, writer),
            HirLiteral::Ascii(sym) => {
                writer.write("'");
                writer.write(self.interner.resolve(*sym));
                writer.write("'");
            }
            HirLiteral::Bytes(sym) => {
                writer.write("|");
                writer.write(self.interner.resolve(*sym));
                writer.write("|");
            }
            HirLiteral::JsonValue(value) => {
                self.write_json_value(value, writer);
            }
            HirLiteral::Regex(pattern, _flags) => {
                writer.write(surface.type_surface(TypeBindingKind::Primitive(Primitive::Regex)));
                writer.write(" /");
                self.write_regex_body(*pattern, writer);
                writer.write("/");
            }
            HirLiteral::Bool(value) => {
                writer.write(surface.contextual_keyword(if *value {
                    radix_lexer::KeywordId::Verum
                } else {
                    radix_lexer::KeywordId::Falsum
                }));
            }
            HirLiteral::Nil => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Nulla))
            }
        }
    }

    /// Write an inferred regex literal as `_ /…/` rather than materializing its
    /// `regex` type word. This preserves the distinction between a non-null
    /// regex value inferred into an optional slot and the optional type-word
    /// literal form.
    pub(super) fn write_inferred_regex_literal(&self, pattern: Symbol, writer: &mut CodeWriter) {
        writer.write("_ /");
        self.write_regex_body(pattern, writer);
        writer.write("/");
    }

    /// Write the raw body of an inline regex literal (`/…/`).
    ///
    /// The HIR pattern is the raw slash-literal body, so a `/` whose preceding
    /// backslash run is even is written as `\/`, while
    /// `\/` already in the pattern stays unchanged and `\\` counts as an
    /// escaped backslash rather than escaping a following `/`.
    fn write_regex_body(&self, pattern: Symbol, writer: &mut CodeWriter) {
        let text = self.interner.resolve(pattern);
        let mut body = String::with_capacity(text.len());
        let mut escaped = false;
        for ch in text.chars() {
            if escaped {
                body.push(ch);
                escaped = false;
            } else if ch == '\\' {
                body.push(ch);
                escaped = true;
            } else if ch == '/' {
                body.push('\\');
                body.push(ch);
            } else {
                body.push(ch);
            }
        }
        writer.write(&body);
    }

    /// Append raw interned text, preferring guillemets when `"..."` cannot contain it.
    ///
    /// A short string keeps its authored escapes. A block literal is written with its
    /// decoded value, because `«…»` is backslash-raw; its line breaks are written `↵` so the
    /// block stays on one line, and a value that cannot sit inside guillemets (unbalanced
    /// `«`/`»`, a leading line break, `↵`, `\r`) is emitted as an escaped `"…"` instead. `write_raw` keeps multiline content free of writer indentation.
    pub(super) fn write_text_literal(&self, sym: Symbol, writer: &mut CodeWriter) {
        let text = self.interner.resolve(sym);
        if text_needs_guillemets(text) {
            // A block literal is interned in short-string escape form; emit its
            // value verbatim when `«…»` can hold it, else as an escaped `"…"`.
            let decoded = decode_textus_literal(text);
            if guillemet_raw_safe(&decoded) {
                writer.write("«");
                // The writer indents after a raw line break, which would enter the
                // value; the newline glyph keeps a block literal on one line.
                writer.write_raw(&decoded.replace('\n', NEWLINE_GLYPH_STR));
                writer.write("»");
            } else {
                writer.write("\"");
                writer.write_raw(&encode_textus_literal(&decoded));
                writer.write("\"");
            }
        } else if !self.format_style.is_preserve() && text.contains("\\\"") {
            let decoded = decode_textus_literal(text);
            if decoded.contains('"')
                && !decoded.chars().any(char::is_control)
                && guillemet_raw_safe(&decoded)
            {
                writer.write("«");
                writer.write_raw(&decoded);
                writer.write("»");
            } else {
                self.write_quoted_symbol(sym, writer);
            }
        } else {
            self.write_quoted_symbol(sym, writer);
        }
    }

    /// Emit an already-decoded text literal using the same delimiter policy as
    /// [`Self::write_text_literal`] so synthesized template literals are idempotent
    /// under re-emission.
    pub(super) fn write_decoded_text_literal(&self, decoded: &str, writer: &mut CodeWriter) {
        let encoded = encode_textus_literal(decoded);
        if text_needs_guillemets(&encoded) {
            if guillemet_raw_safe(decoded) {
                writer.write("«");
                writer.write_raw(&decoded.replace('\n', NEWLINE_GLYPH_STR));
                writer.write("»");
            } else {
                writer.write("\"");
                writer.write_raw(&encoded);
                writer.write("\"");
            }
        } else if !self.format_style.is_preserve()
            && encoded.contains("\\\"")
            && decoded.contains('"')
            && !decoded.chars().any(char::is_control)
            && guillemet_raw_safe(decoded)
        {
            writer.write("«");
            writer.write_raw(decoded);
            writer.write("»");
        } else {
            writer.write("\"");
            writer.write_raw(&encoded);
            writer.write("\"");
        }
    }

    /// Append an authored build-time embed (`insere "path"`), without opening the path.
    ///
    /// `path` is source text in this generator's interner; text-literal delimiter selection
    /// is shared with ordinary string literals.
    pub(super) fn write_insere(
        &self,
        path: Symbol,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(surface.keyword(TokenKind::Insere));
        writer.write(" ");
        self.write_text_literal(path, writer);
    }

    /// Return a locale-independent float spelling, retaining a decimal point for whole values.
    ///
    /// Finite values use Rust's `f64` display with `.0` added when no point or exponent exists.
    /// Infinities use `∞`/`-∞`; NaN uses the universal `NaN` literal. No authored decimal
    /// precision can be recovered from an `f64`.
    pub(super) fn format_float_literal(&self, value: f64) -> String {
        if value.is_nan() {
            return "NaN".to_owned();
        }
        if value.is_infinite() {
            return if value.is_sign_negative() {
                "-∞".to_owned()
            } else {
                "∞".to_owned()
            };
        }

        let rendered = value.to_string();
        if rendered.contains('.') || rendered.contains('e') || rendered.contains('E') {
            rendered
        } else {
            format!("{rendered}.0")
        }
    }

    /// Append double-quoted interned source text without adding or normalizing escapes.
    ///
    /// `sym` must belong to this generator's interner and already be safe inside quotes.
    /// Unlike `write_text_literal`, this helper never switches delimiters.
    pub(super) fn write_quoted_symbol(&self, sym: Symbol, writer: &mut CodeWriter) {
        writer.write("\"");
        writer.write(self.interner.resolve(sym));
        writer.write("\"");
    }

    /// Recursively print a compile-time JSON tree, retaining member and element order.
    ///
    /// Empty objects and arrays have no inner spaces. Strings retain raw source escapes;
    /// booleans and null always use JSON's English spellings, independent of the Faber locale.
    /// Float values use the shared formatter, not an authored digit-text witness.
    fn write_json_value(&self, value: &radix_syntax::JsonValue, writer: &mut CodeWriter) {
        use radix_syntax::JsonValue;
        match value {
            JsonValue::Object(members) => {
                writer.write("{");
                if !members.is_empty() {
                    writer.write(" ");
                    for (index, member) in members.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        self.write_quoted_symbol(member.key, writer);
                        writer.write(": ");
                        self.write_json_value(&member.value, writer);
                    }
                    writer.write(" ");
                }
                writer.write("}");
            }
            JsonValue::Array(elements) => {
                writer.write("[");
                for (index, element) in elements.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    self.write_json_value(element, writer);
                }
                writer.write("]");
            }
            JsonValue::String(sym) => self.write_quoted_symbol(*sym, writer),
            JsonValue::Int(n) => writer.write(&n.to_string()),
            JsonValue::Float(n) => writer.write(&self.format_float_literal(*n)),
            JsonValue::Bool(b) => writer.write(if *b { "true" } else { "false" }),
            JsonValue::Null => writer.write("null"),
        }
    }

    /// Append caller-provided text between double quotes without reconstructing escapes.
    ///
    /// The caller must supply source-safe text; this does not validate quotes or line breaks.
    pub(super) fn write_quoted_text(&self, text: &str, writer: &mut CodeWriter) {
        writer.write("\"");
        writer.write(text);
        writer.write("\"");
    }

    /// Append a symbol's source spelling between double quotes, without escape reconstruction.
    ///
    /// The symbol must belong to this generator's interner and already be quote-safe.
    /// `symbol_to_string` preserves the interned spelling; it does not sanitize identifiers.
    pub(super) fn write_symbol_literal(&self, symbol: Symbol, writer: &mut CodeWriter) {
        writer.write("\"");
        writer.write(&self.symbol_to_string(symbol));
        writer.write("\"");
    }
}
