//! Formatting and string-template emission for the Rust backend.
//!
//! This module is the boundary between Faber's user-facing text forms and Rust
//! formatting macros. It escapes Rust format braces, maps Faber `§` template
//! holes to positional or sequential Rust slots, and chooses display/debug
//! formatting from HIR type information.
//!
//! INVARIANTS
//! ==========
//! - Template conversion only rewrites formatting metacharacters; literal text
//!   remains byte-for-byte except for Rust format escaping.
//! - `rust_scribe_format` is the shared slot chooser for each Scribe element
//!   and each `§` template hole: `{}` is used for primitives and literal
//!   primitives, while `{:?}` is used for composites or unknown values where
//!   Display is not promised. Both paths also emit their argument through
//!   `generate_format_arg_expr`.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Uniform result channel for caller symmetry.
#![allow(clippy::unnecessary_wraps)]

// WHY: these crates' hygiene ratchets forbid discarded or panicking results in src,
// so the Clippy-preferred `write!` form is not available for String appends here.
macro_rules! push_format {
    ($dst:expr, $($args:tt)*) => {{
        #[allow(clippy::format_push_string)]
        $dst.push_str(&format!($($args)*));
    }};
}

use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::runtime_api::{
    DEC_FMT, DEC_FMT_LIST, DEC_FMT_OPTION, DEC_FMT_OPTION_WITH, DISPLAY_BIVALENS,
    DISPLAY_BIVALENS_WITH, DISPLAY_DISPLAY_TOKENS, DISPLAY_FRACTUS, DISPLAY_OPTION,
    DISPLAY_OPTION_BIVALENS, DISPLAY_OPTION_BIVALENS_WITH, DISPLAY_OPTION_FRACTUS,
    DISPLAY_OPTION_FRACTUS_WITH, DISPLAY_OPTION_VACUUM, DISPLAY_OPTION_VACUUM_WITH,
    DISPLAY_OPTION_WITH, DISPLAY_TEXT_PAYLOAD, DISPLAY_VALOR, DISPLAY_VALOR_WITH,
};

use super::{
    CodegenError, DefId, ExprEmitter, HirExpression, HirExpressionKind, HirLiteral, HirParamMode,
    Primitive, RustCodegen, Symbol, Type, TypeId, TypeTable, binding_stores_option_in_mut_position,
    narrowed_use_requires_option_unwrap, optional_value_type, type_from_id,
    write_narrowed_option_unwrap_suffix,
};

/// Pure template conversion (test-side projection of the slot walk the
/// emitter now performs piecewise; cited by the EOT-5B byte-identity lemma).
#[cfg(test)]
pub(super) fn rust_format_template(
    template: &str,
    args: &[HirExpression],
    types: &TypeTable,
) -> String {
    // Faber templates use `§`/`§0` placeholders. Rust format strings use braces,
    // so user-authored braces must be doubled before the template reaches
    // `format!`.
    let mut out = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    let mut next_arg = 0usize;
    while let Some(ch) = chars.next() {
        match ch {
            '{' => out.push_str("{{"),
            '}' => out.push_str("}}"),
            '§' => {
                let mut index = String::new();
                while let Some(next) = chars.peek().copied() {
                    if !next.is_ascii_digit() {
                        break;
                    }
                    index.push(next);
                    chars.next();
                }
                let arg_index = if index.is_empty() {
                    let current = next_arg;
                    next_arg += 1;
                    current
                } else {
                    index.parse::<usize>().unwrap_or(usize::MAX)
                };
                let format = args
                    .get(arg_index)
                    .map_or("{}", |arg| rust_scribe_format(arg, types));
                push_template_slot(
                    &mut out,
                    (!index.is_empty()).then_some(index.as_str()),
                    format,
                );
            }
            _ => push_template_char(&mut out, ch),
        }
    }
    out
}

/// Escape literal characters inside a Rust format string so embedded `"` and `\`
/// do not break the `format!("...")` call that surrounds the template body.
fn push_template_char(out: &mut String, ch: char) {
    match ch {
        '\\' => out.push_str("\\\\"),
        '"' => out.push_str("\\\""),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        _ => out.push(ch),
    }
}

/// Recover a Rust string-literal body from a format-literal body.
///
/// Format strings double braces, but a plain Rust string does not interpret
/// those escapes. Other Rust source escapes stay intact for the string writer.
fn unescape_format_literal_braces(format: &str) -> String {
    let mut raw = String::with_capacity(format.len());
    let mut chars = format.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                raw.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                raw.push('}');
            }
            _ => raw.push(ch),
        }
    }
    raw
}

#[cfg(test)]
fn push_template_slot(out: &mut String, index: Option<&str>, format: &'static str) {
    out.push('{');
    if let Some(index) = index {
        out.push_str(index);
    }
    if format == "{:?}" {
        out.push_str(":?");
    }
    out.push('}');
}

/// Space-joined `{}`/`{:?}` slots for a scribe argument list (test-side
/// projection of the [`rust_scribe_format`] choice table; cited by the
/// EOT-5B byte-identity lemma).
#[cfg(test)]
pub(super) fn rust_scribe_format_string(args: &[HirExpression], types: &TypeTable) -> String {
    args.iter()
        .map(|arg| rust_scribe_format(arg, types))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
pub(super) fn rust_scribe_format(expr: &HirExpression, types: &TypeTable) -> &'static str {
    rust_scribe_format_with(None, expr, types)
}

pub(super) fn rust_scribe_format_for(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> &'static str {
    rust_scribe_format_with(Some(codegen), expr, types)
}

fn rust_scribe_format_with(
    codegen: Option<&RustCodegen<'_>>,
    expr: &HirExpression,
    types: &TypeTable,
) -> &'static str {
    // Literal primitives can use Display even before type attribution is present.
    if matches!(
        expr.kind,
        HirExpressionKind::Literal(
            HirLiteral::String(_)
                | HirLiteral::Int(_)
                | HirLiteral::Infinity
                | HirLiteral::NaN
                | HirLiteral::Float(_)
                | HirLiteral::Bool(_),
        )
    ) {
        return "{}";
    }

    if faber_display_arg_with(codegen, expr, types).is_some() {
        return "{}";
    }

    if let Some(codegen) = codegen
        && let Some(ty) =
            display_type(expr, types, Some(codegen)).map(|ty| types.peel_access_marker(ty).1)
    {
        if crate::decl::is_builtin_fault_enum_type(codegen, ty, types) {
            return "{}";
        }
        if let Type::Union(members) = type_from_id(ty, types)
            && crate::heritage::union_is_nominal(&members, types)
            && members
                .iter()
                .any(|member| crate::decl::is_builtin_fault_enum_type(codegen, *member, types))
        {
            return "{}";
        }
    }

    // A range prints its glyph form (`2‥5`, `0…9 per 3`) through
    // `Intervallum`'s Display, not its Debug struct dump. Only an integer
    // bound carries a Display `Intervallum`; any other bound keeps Debug.
    if let Some(ty) = display_type(expr, types, codegen).map(|ty| types.peel_access_marker(ty).1)
        && let Type::Range(bound, _) = &type_from_id(ty, types)
        && radix_types::numeric_width::numerus_integer_width(types, *bound).is_some()
    {
        return "{}";
    }

    match display_type(expr, types, codegen).map(|ty| types.peel_access_marker(ty).1) {
        Some(ty)
            if matches!(
                type_from_id(ty, types),
                Type::Primitive(
                    Primitive::String
                        | Primitive::Int
                        | Primitive::Signed
                        | Primitive::Unsigned
                        | Primitive::Float
                        | Primitive::Bool
                        | Primitive::Ascii
                        | Primitive::Regex
                        | Primitive::Void,
                ) | Type::BoundedString { .. }
                    | Type::BoundedBytes { .. }
                    | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            ) =>
        {
            "{}"
        }
        _ => "{:?}",
    }
}

enum FaberDisplayArg {
    Decimal,
    DecimalList,
    OptionDecimal,
    Ascii,
    Boolean,
    Float,
    None,
    OptionDisplay,
    OptionBoolean,
    OptionFloat,
    OptionUnit,
    OptionShow(TypeId),
    ValueUnion,
    /// A `json` document prints as the dynamic value it wraps (the JSON text
    /// the other targets print), through `display::valor` on `Json::as_valor`.
    Json,
    /// A list or text-keyed map holding `valor`/`json` data prints in the
    /// dynamic display, as the runner prints it: the collection is lifted into
    /// a `Valor` and shown through `display::valor` (bare text, sorted keys).
    DynamicComposite,
    /// A `lista` or `tabula` whose members print differently from Rust's
    /// `Debug` (text quoted, `verum`/`falsum`, bare options, Faber floats,
    /// decimals).
    ListShow,
    /// A tensor prints as its flat row-major values, each through the Faber
    /// element display (the MIR runner's and the other targets' form).
    TensorFlat,
    /// A raw-bits `bN` prints as hex at its full width (`0x7f`, `0x007f`).
    Bits(radix_types::BitsWidth),
}

/// The type the display paths should use for `expr`.
///
/// A catch binding typed `ignotum` by typecheck is emitted as the concrete
/// local error type; emission installs that type as the binding's type for the
/// catch body, so display choices must consult it instead of the stale HIR type.
fn display_type(
    expr: &HirExpression,
    types: &TypeTable,
    codegen: Option<&RustCodegen<'_>>,
) -> Option<TypeId> {
    let ty = expr.ty?;
    if let Some(codegen) = codegen
        && let HirExpressionKind::Path(def_id) = &expr.kind
        && matches!(
            type_from_id(types.peel_access_marker(ty).1, types),
            Type::Primitive(Primitive::Unknown)
        )
        && let Some(binding_ty) = codegen.binding_type(*def_id)
    {
        return Some(binding_ty);
    }
    Some(ty)
}

fn faber_display_arg_with(
    codegen: Option<&RustCodegen<'_>>,
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<FaberDisplayArg> {
    let (marker, ty) = types.peel_access_marker(display_type(expr, types, codegen)?);
    if let Some(inner) = optional_value_type(ty, types) {
        let arg = option_display_arg(inner, types);
        // A present non-Display payload (`list<int> ∪ none`, a genus, raw
        // bits) prints through the composite `show` template, which matches
        // `Option<T>` and prints the payload or the none token. Only a unit
        // payload (`nihil ∪ none`) keeps the payload-less vacuum helper.
        if matches!(arg, Some(FaberDisplayArg::OptionUnit))
            && matches!(type_from_id(ty, types), Type::Option(_))
            && !matches!(
                type_from_id(inner, types),
                Type::Primitive(Primitive::None | Primitive::Void)
            )
        {
            return Some(FaberDisplayArg::ListShow);
        }
        // A ref/mut optional cursor stores `Option<&T>`, not Faber's dynamic
        // union carrier. Match that option directly so None uses the Faber
        // token and a present composite is shown as its payload, not `Some(..)`.
        if matches!(
            marker,
            Some(radix_types::AccessMarker::Ref | radix_types::AccessMarker::Mut)
        ) && matches!(arg, Some(FaberDisplayArg::OptionUnit))
            && !matches!(
                type_from_id(inner, types),
                Type::Primitive(Primitive::None | Primitive::Void)
            )
        {
            return Some(FaberDisplayArg::OptionShow(inner));
        }
        return arg;
    }

    match type_from_id(ty, types) {
        Type::Array(_) | Type::Map(..)
            if holds_dynamic_data(ty, types, 0) && lifts_to_value(ty, types, 0) =>
        {
            Some(FaberDisplayArg::DynamicComposite)
        }
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
            Some(FaberDisplayArg::Ascii)
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            Some(FaberDisplayArg::Decimal)
        }
        Type::Array(elem) | Type::RangedArray { element: elem, .. }
            if is_decimal_type(elem, types) =>
        {
            Some(FaberDisplayArg::DecimalList)
        }
        Type::Array(elem)
        | Type::RangedArray { element: elem, .. }
        | Type::Vector(elem, _)
        | Type::Matrix(elem, _)
            if crate::show::composite_needs_show(elem, types) =>
        {
            Some(FaberDisplayArg::ListShow)
        }
        Type::BoundedBytes { .. } if marker == Some(radix_types::AccessMarker::Ref) => {
            Some(FaberDisplayArg::ListShow)
        }
        Type::BoundedArray { .. } | Type::Tuple(_) | Type::Set(_) => {
            Some(FaberDisplayArg::ListShow)
        }
        // A queue or a stack prints its carrier as a list; `Fenestra`'s own
        // `Debug` is a struct dump (queue-stack corpus).
        Type::Queue(_) | Type::Stack(_) | Type::BoundedQueue { .. } | Type::BoundedStack { .. } => {
            Some(FaberDisplayArg::ListShow)
        }
        Type::Tensor(..) => Some(FaberDisplayArg::TensorFlat),
        Type::Bits(width) => Some(FaberDisplayArg::Bits(width)),
        Type::Map(..) if crate::show::composite_needs_show(ty, types) => {
            Some(FaberDisplayArg::ListShow)
        }
        Type::Primitive(Primitive::Bool) => Some(FaberDisplayArg::Boolean),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some(FaberDisplayArg::Float)
        }
        Type::Primitive(Primitive::None) => Some(FaberDisplayArg::None),
        Type::Primitive(Primitive::Value | Primitive::Unknown) => Some(FaberDisplayArg::ValueUnion),
        Type::Primitive(Primitive::Json) => Some(FaberDisplayArg::Json),
        // All-primitive unions keep the dynamic value Display path (U2);
        // nominal (sealed-wrapper) unions print through their Debug derive,
        // matching how plain genera print.
        Type::Union(variants)
            if !variants.is_empty() && !crate::heritage::union_is_nominal(&variants, types) =>
        {
            Some(FaberDisplayArg::ValueUnion)
        }
        _ => None,
    }
}

/// Whether `ty` holds `valor`/`json` data through lists, maps or options: the
/// runner shows such a value in its dynamic display (`dynamic_display_type`).
fn holds_dynamic_data(ty: TypeId, types: &TypeTable, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match type_from_id(ty, types) {
        Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown) => true,
        Type::Array(element) | Type::Map(_, element) | Type::Option(element) => {
            holds_dynamic_data(element, types, depth + 1)
        }
        _ => false,
    }
}

/// Whether a value of `ty` converts into `faber::Valor` through the runtime's `From`
/// impls: dynamic data, plain scalars, `Vec`s of those and text-keyed maps of those.
fn lifts_to_value(ty: TypeId, types: &TypeTable, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match type_from_id(ty, types) {
        Type::Primitive(
            Primitive::Value
            | Primitive::Json
            | Primitive::Unknown
            | Primitive::String
            | Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Bool,
        ) => true,
        Type::Array(element) => lifts_to_value(element, types, depth + 1),
        Type::Map(key, value) => {
            matches!(type_from_id(key, types), Type::Primitive(Primitive::String))
                && lifts_to_value(value, types, depth + 1)
        }
        _ => false,
    }
}

fn is_decimal_type(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        type_from_id(ty, types),
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
    )
}

fn option_display_arg(inner: TypeId, types: &TypeTable) -> Option<FaberDisplayArg> {
    if is_decimal_type(inner, types) {
        return Some(FaberDisplayArg::OptionDecimal);
    }
    match type_from_id(inner, types) {
        Type::Primitive(
            Primitive::String
            | Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Ascii
            | Primitive::Regex,
        )
        | Type::SizedNumeric(Primitive::Int, _) => Some(FaberDisplayArg::OptionDisplay),
        Type::Primitive(Primitive::Bool) => Some(FaberDisplayArg::OptionBoolean),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some(FaberDisplayArg::OptionFloat)
        }
        // Non-Display option inners must not fall through to `{:?}` (Rust
        // prints `None`). Prefer Faber `nihil` via `display::option_vacuum`.
        _ => Some(FaberDisplayArg::OptionUnit),
    }
}

/// Identity of an argument in one template scope.
///
/// Nested templates reuse local positional indices, so the scope is part of
/// the identity used to deduplicate positional arguments in the outer plan.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FormatArgIdentity {
    scope: usize,
    index: usize,
}

/// One planned piece of a format call: literal text or a positional slot.
enum FormatPiece<'a> {
    Text(String),
    Slot {
        arg: &'a HirExpression,
        arg_identity: FormatArgIdentity,
        debug: bool,
    },
}

#[derive(Default)]
struct FormatPlanBuilder<'a> {
    pieces: Vec<FormatPiece<'a>>,
    /// Parallel to `pieces`: the argument an inline-capture piece replaced.
    inline_args: Vec<Option<&'a HirExpression>>,
    /// Slot-bearing pieces (positional or inline-captured) — a format string
    /// with any slot is never a plain literal.
    slots: usize,
    next_scope: usize,
}

impl FormatPlanBuilder<'_> {
    fn next_scope(&mut self) -> usize {
        let scope = self.next_scope;
        self.next_scope += 1;
        scope
    }
}

/// Planned format call: the final format-string literal plus the args that
/// stay positional, in emission order (SCR-09P-01).
struct FormatPlan<'a> {
    format: String,
    positional: Vec<&'a HirExpression>,
    /// The template contained at least one slot (positional or inline) — a
    /// literal-only format string is `clippy::useless_format`.
    had_slots: bool,
    /// The whole call is exactly one display `{}` slot over one argument —
    /// the `clippy::useless_format` shape when that argument is a `textus`.
    single_display_slot: bool,
    /// The single piece is an inline capture; carries the captured argument
    /// and name (the `useless_format` substitution needs them to keep the
    /// value owned-by-copy).
    single_inline: Option<(&'a HirExpression, String)>,
}

impl<'a> FormatPlanBuilder<'a> {
    /// Literal text entering the format string: user braces double and Rust
    /// string metacharacters escape, exactly like template conversion.
    fn push_escaped_text(&mut self, text: &str) {
        let mut escaped = String::with_capacity(text.len());
        for ch in text.chars() {
            match ch {
                '{' => escaped.push_str("{{"),
                '}' => escaped.push_str("}}"),
                _ => push_template_char(&mut escaped, ch),
            }
        }
        self.pieces.push(FormatPiece::Text(escaped));
        self.inline_args.push(None);
    }

    fn push_plain_text(&mut self, text: &str) {
        self.pieces.push(FormatPiece::Text(text.to_owned()));
        self.inline_args.push(None);
    }

    /// Inline capture `{name}` / `{name:?}` — the arg leaves the positional
    /// list; the slot reads the binding by reference, once, exactly like a
    /// positional slot would.
    fn push_inline_slot(&mut self, name: &str, debug: bool, arg: &'a HirExpression) {
        let slot = if debug {
            format!("{{{name}:?}}")
        } else {
            format!("{{{name}}}")
        };
        self.pieces.push(FormatPiece::Text(slot));
        self.inline_args.push(Some(arg));
        self.slots += 1;
    }
}

/// True for names that are legal Rust identifiers (hygiene prefixes
/// included); qualified paths and placeholders stay positional.
fn is_rust_ident(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

/// Render the slot argument exactly as the positional arm would emit it
/// (`generate_format_arg_expr`, not bare `expr`) into a scratch writer —
/// the inline decision tests the real bytes rather than predicting which
/// arm fires. Emission is pure string building, so a later positional
/// re-emission is byte-identical and side-effect free.
fn captured_format_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
) -> Result<String, CodegenError> {
    let mut scratch = CodeWriter::new();
    let mut probe = ExprEmitter {
        codegen: emitter.codegen,
        types: emitter.types,
        writer: &mut scratch,
        expected_ty: emitter.expected_ty,
        policy: emitter.policy,
        counted_list_reservation: None,
        counted_list_fill: None,
        expr_overrides: Vec::new(),
        peeled_witness_args: Vec::new(),
        in_wrapping_store_value: false,
    };
    generate_format_arg_expr(&mut probe, arg)?;
    Ok(scratch.finish())
}

/// Resolve one template slot (SCR-09P-01): string literals splice their text
/// into the format string, a singly-referenced nested `format!` flattens into
/// the outer template, bare binding names inline as `{name}`, and everything
/// else stays positional. Splicing and inlining never duplicate an argument
/// expression, so evaluation order and evaluation count are preserved.
fn process_format_slot<'a>(
    builder: &mut FormatPlanBuilder<'a>,
    emitter: &mut ExprEmitter<'_, '_>,
    args: &'a [HirExpression],
    arg_index: usize,
    scope: usize,
    debug: bool,
    refcounts: &[usize],
) -> Result<(), CodegenError> {
    let Some(arg) = args.get(arg_index) else {
        // Out-of-range explicit index keeps the legacy bare slot.
        builder.push_plain_text(if debug { "{:?}" } else { "{}" });
        return Ok(());
    };
    if !debug {
        if let HirExpressionKind::Literal(HirLiteral::String(sym)) = &arg.kind {
            let text = super::literal::decoded_text_payload(emitter.codegen, *sym);
            builder.push_escaped_text(&text);
            return Ok(());
        }
        if let HirExpressionKind::FormatCall(inner_template, inner_args) = &arg.kind
            && refcounts.get(arg_index).copied().unwrap_or(0) == 1
        {
            let inner = super::literal::decoded_text_payload(emitter.codegen, *inner_template);
            append_template_pieces(builder, emitter, &inner, inner_args)?;
            return Ok(());
        }
    }
    let captured = captured_format_arg(emitter, arg)?;
    if is_rust_ident(&captured) && !captured.is_empty() {
        // Bare binding name — the only shape a format slot can capture.
        builder.push_inline_slot(&captured, debug, arg);
        return Ok(());
    }
    builder.slots += 1;
    builder.inline_args.push(None);
    builder.pieces.push(FormatPiece::Slot {
        arg,
        arg_identity: FormatArgIdentity {
            scope,
            index: arg_index,
        },
        debug,
    });
    Ok(())
}

/// Parse a Faber `§` template into planned pieces, mirroring
/// [`rust_format_template`]'s walk (same sequential/explicit index rules).
fn append_template_pieces<'a>(
    builder: &mut FormatPlanBuilder<'a>,
    emitter: &mut ExprEmitter<'_, '_>,
    template: &str,
    args: &'a [HirExpression],
) -> Result<(), CodegenError> {
    let scope = builder.next_scope();
    let mut refcounts = vec![0usize; args.len()];
    let mut chars = template.chars().peekable();
    let mut next_arg = 0usize;
    while let Some(ch) = chars.next() {
        if ch != '§' {
            continue;
        }
        let mut index = String::new();
        while let Some(next) = chars.peek().copied() {
            if !next.is_ascii_digit() {
                break;
            }
            index.push(next);
            chars.next();
        }
        let arg_index = if index.is_empty() {
            let current = next_arg;
            next_arg += 1;
            current
        } else {
            index.parse::<usize>().unwrap_or(usize::MAX)
        };
        if let Some(count) = refcounts.get_mut(arg_index) {
            *count += 1;
        }
    }

    let mut chars = template.chars().peekable();
    let mut next_arg = 0usize;
    while let Some(ch) = chars.next() {
        match ch {
            '{' => builder.push_plain_text("{{"),
            '}' => builder.push_plain_text("}}"),
            '§' => {
                let mut index = String::new();
                while let Some(next) = chars.peek().copied() {
                    if !next.is_ascii_digit() {
                        break;
                    }
                    index.push(next);
                    chars.next();
                }
                let arg_index = if index.is_empty() {
                    let current = next_arg;
                    next_arg += 1;
                    current
                } else {
                    index.parse::<usize>().unwrap_or(usize::MAX)
                };
                let debug = args.get(arg_index).is_some_and(|arg| {
                    rust_scribe_format_for(emitter.codegen, arg, emitter.types) == "{:?}"
                });
                process_format_slot(builder, emitter, args, arg_index, scope, debug, &refcounts)?;
            }
            _ => {
                let mut escaped = String::new();
                push_template_char(&mut escaped, ch);
                builder.push_plain_text(&escaped);
            }
        }
    }
    Ok(())
}

/// Join planned pieces into the final format string and positional arg list.
/// Slots keep implicit `{}` numbering only while original arg indices are
/// strictly increasing; any repeat or reorder switches every remaining slot
/// to explicit indices (which always match the positional order).
fn finalize_format_plan(builder: FormatPlanBuilder<'_>) -> FormatPlan<'_> {
    let single_display_slot = builder.pieces.len() == 1
        && matches!(builder.pieces[0], FormatPiece::Slot { debug: false, .. });
    let builder_slots = builder.slots;
    let single_inline = if builder.pieces.len() == 1 && builder.inline_args[0].is_some() {
        match &builder.pieces[0] {
            FormatPiece::Text(text) => builder.inline_args[0].map(|arg| {
                (
                    arg,
                    text.trim_matches(['{', '}'])
                        .trim_end_matches(":?")
                        .to_owned(),
                )
            }),
            FormatPiece::Slot { .. } => None,
        }
    } else {
        None
    };
    let mut format = String::new();
    let mut positional: Vec<&HirExpression> = Vec::new();
    let mut positions: Vec<(FormatArgIdentity, usize)> = Vec::new();
    let mut last_arg_identity: Option<FormatArgIdentity> = None;
    let mut implicit = true;
    for piece in &builder.pieces {
        let FormatPiece::Slot { arg_identity, .. } = piece else {
            continue;
        };
        if last_arg_identity.is_some_and(|last| *arg_identity <= last) {
            implicit = false;
        }
        last_arg_identity = Some(*arg_identity);
    }
    for piece in builder.pieces {
        match piece {
            FormatPiece::Text(text) => format.push_str(&text),
            FormatPiece::Slot {
                arg,
                arg_identity,
                debug,
            } => {
                let pos = if let Some((_, pos)) = positions
                    .iter()
                    .find(|(identity, _)| *identity == arg_identity)
                {
                    *pos
                } else {
                    let pos = positional.len();
                    positions.push((arg_identity, pos));
                    positional.push(arg);
                    pos
                };
                match (implicit, debug) {
                    (true, false) => format.push_str("{}"),
                    (true, true) => format.push_str("{:?}"),
                    (false, false) => {
                        push_format!(format, "{{{pos}}}");
                    }
                    (false, true) => {
                        push_format!(format, "{{{pos}:?}}");
                    }
                }
            }
        }
    }
    FormatPlan {
        format,
        positional,
        had_slots: builder_slots > 0,
        single_display_slot,
        single_inline,
    }
}

/// A `textus`-typed argument (peeled of access markers).
fn arg_is_text(arg: &HirExpression, types: &TypeTable) -> bool {
    arg.ty
        .map(|ty| types.peel_access_marker(ty).1)
        .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Primitive(Primitive::String)))
}

/// Independent line-format oracle for the template byte parity tests.
#[cfg(test)]
pub(super) fn generate_scribe_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    args: &[HirExpression],
) -> Result<(), CodegenError> {
    let function_name = "println";
    if args.is_empty() {
        emitter.writer.write("faber::stdout::");
        emitter.writer.write(function_name);
        emitter.writer.write("(format_args!(\"\"))");
        return Ok(());
    }

    let mut builder = FormatPlanBuilder::default();
    let scope = builder.next_scope();
    let refcounts = vec![1usize; args.len()];
    for (index, arg) in args.iter().enumerate() {
        if index > 0 {
            builder.push_plain_text(" ");
        }
        let debug = rust_scribe_format_for(emitter.codegen, arg, emitter.types) == "{:?}";
        process_format_slot(&mut builder, emitter, args, index, scope, debug, &refcounts)?;
    }
    let plan = finalize_format_plan(builder);
    emitter.writer.write("faber::stdout::");
    emitter.writer.write(function_name);
    emitter.writer.write("(format_args!(\"");
    emitter.writer.write(&plan.format);
    emitter.writer.write("\"");
    for arg in plan.positional {
        emitter.writer.write(", ");
        generate_format_arg_expr(emitter, arg)?;
    }
    emitter.writer.write("))");
    Ok(())
}

/// True when `arg` is a narrowed `Path` with option-shaped storage. Rust parameter storage is
/// `Option<&mut T>` (`in`), `Option<&T>` (`de`), or `Option<T>` (owned) for
/// `sponte` optional params; nullable-TYPE params (non-`sponte`, declared
/// `Option<T>`) store `&mut Option<T>` (`in`) / `&Option<T>` (`de`) /
/// `Option<T>` (owned). Format/display arms must unwrap that Option storage
/// before applying a payload transformation (the E0308/E0599 classes) — but
/// only on a narrowed use (HIR use-site type is the non-null core); a
/// non-narrowed `Option<T>`-typed arg keeps its `Option` display. The
/// Option-storage fact is the shared `narrowed_option_storage` predicate
/// (`binding_stores_option` for `sponte` optional params, or the declared
/// `Option<T>` type for nullable-TYPE params), applied via
/// `narrowed_use_requires_option_unwrap` so the display arms stay aligned
/// with the other narrowed-use seams instead of duplicating the check.
fn option_storing_binding(arg: &HirExpression, emitter: &ExprEmitter<'_, '_>) -> Option<DefId> {
    let HirExpressionKind::Path(def_id) = &arg.kind else {
        return None;
    };
    narrowed_use_requires_option_unwrap(emitter, arg).then_some(*def_id)
}

/// True for `de`/`in` parameter storage: the narrowed unwrap produces a
/// `&T`/`&mut T` reborrow, so value-taking display payloads need an explicit
/// deref to reach the payload value.
fn borrowed_param_mode(codegen: &RustCodegen<'_>, def_id: DefId) -> bool {
    matches!(
        codegen.binding_param_mode(def_id),
        Some(HirParamMode::Ref | HirParamMode::Mut)
    )
}

/// Emit the receiver for a format/display argument. Option-storing bindings
/// unwrap to the inner value — a `&mut T` reborrow for optional `in` storage
/// (`Option<&mut T>`) and nullable-type `in` storage (`&mut Option<T>`), a
/// clone unwrap for `de`/owned storage (see
/// `write_narrowed_option_unwrap_suffix`) — so payload transformations see
/// `&mut T`/`&T`/`T` instead of the `Option`. With `deref_borrowed`, a
/// borrowed (`de`/`in`) narrowed receiver is deref'ed up front for
/// value-taking payloads (`display::bivalens(bool)`, `display::fractus(f64)`).
/// Every other argument emits its expression unchanged.
fn write_format_arg_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    deref_borrowed: bool,
) -> Result<(), CodegenError> {
    let Some(def_id) = option_storing_binding(arg, emitter) else {
        emitter.expr(arg)?;
        return Ok(());
    };
    if deref_borrowed && borrowed_param_mode(emitter.codegen, def_id) {
        emitter.writer.write("*");
    }
    if super::write_shadowed_read(emitter.codegen, emitter.types, arg, emitter.writer) {
        return Ok(());
    }
    emitter.writer.write("(");
    if binding_stores_option_in_mut_position(emitter.codegen, emitter.types, def_id) {
        // `.as_deref_mut()` reborrows from the binding directly; emit the
        // bare path so both `Option<&mut T>` and `&mut Option<T>` storage
        // keep the `(x).as_deref_mut().unwrap()` receiver shape.
        emitter.writer.write(emitter.codegen.resolve_def(def_id));
    } else {
        emitter.expr(arg)?;
    }
    emitter.writer.write(")");
    write_narrowed_option_unwrap_suffix(emitter.codegen, emitter.types, def_id, emitter.writer);
    Ok(())
}

/// The runtime helper that prints a token word: the plain helper for the Latin
/// set (the existing generated text), its `*_with` sibling row otherwise.
fn token_helper(
    emitter: &ExprEmitter<'_, '_>,
    plain: &radix_codegen_shared::runtime_api::RuntimeItem,
    with: &radix_codegen_shared::runtime_api::RuntimeItem,
) -> Result<String, CodegenError> {
    let item = if crate::display_tokens::is_latin(emitter.codegen.display_tokens()) {
        plain
    } else {
        with
    };
    super::exact_int::helper(item)
}

/// Close a [`token_helper`] call: `)` for Latin, `, <tokens>)` for any other set.
fn write_token_call_close(emitter: &mut ExprEmitter<'_, '_>) -> Result<(), CodegenError> {
    let tokens = emitter.codegen.display_tokens();
    if crate::display_tokens::is_latin(tokens) {
        emitter.writer.write(")");
    } else {
        let ty = super::exact_int::helper(&DISPLAY_DISPLAY_TOKENS)?;
        let arg = crate::display_tokens::runtime_arg(&ty, tokens);
        emitter.writer.write(&format!(", {arg})"));
    }
    Ok(())
}

/// Write a `show`-style template with `arg` substituted for `@ARG@`. The
/// template carries its runtime helper call and any borrow syntax; `list_ref`
/// selects the `&(arg)` receiver that `display::show` takes for a collection.
fn write_template_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    template: &str,
    list_ref: bool,
) -> Result<(), CodegenError> {
    let (head, tail) = template.split_once("@ARG@").unwrap_or((template, ""));
    emitter.writer.write(head);
    emitter.writer.write(if list_ref { "&(" } else { "(" });
    emitter.expr(arg)?;
    emitter.writer.write(")");
    emitter.writer.write(tail);
    Ok(())
}

// Recognize powers supported by the fixed-count carrier for formatting or
// subsequent exact arithmetic and checked stores.
pub(super) fn formatted_wide_power<'a>(
    emitter: &ExprEmitter<'_, '_>,
    arg: &'a HirExpression,
) -> Option<(u16, bool, &'a HirExpression, &'a HirExpression)> {
    let width = super::exact_int::integer_width(arg, emitter.types)?;
    if !width.is_over_128_int() {
        return None;
    }
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &arg.kind else {
        return None;
    };
    let method_name = emitter.codegen.resolve_symbol(*method);
    let is_power_glyph = method_name == "__faber_glyph_power:direct";
    let canonical = if is_power_glyph { "power" } else { method_name };
    if radix_intrinsics::IntrinsicId::from_canonical_key(canonical)
        != Some(radix_intrinsics::IntrinsicId::Power)
        || args.len() != 1
        || !super::exact_int::integer_width(receiver, emitter.types)
            .and_then(|width| width.int_bit_width())
            .is_some_and(|bits| bits <= 64)
        || (!is_power_glyph
            && super::call::intrinsics::scalar_arith_is_handled_or_propagating(emitter))
        || !matches!(
            args[0].expr.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_))
        )
    {
        return None;
    }
    Some((
        width.int_bit_width()?,
        width.is_signed_int(),
        receiver,
        &args[0].expr,
    ))
}

fn generate_format_arg_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
) -> Result<(), CodegenError> {
    match faber_display_arg_with(Some(emitter.codegen), arg, emitter.types) {
        Some(FaberDisplayArg::Decimal) => {
            // D2.6: shortest form; an unstored computation shows its exact value.
            emitter
                .writer
                .write(&format!("{}(", super::exact_int::helper(&DEC_FMT)?));
            super::decimal::write_dec(emitter, arg)?;
            emitter.writer.write(")");
        }
        Some(FaberDisplayArg::DecimalList) => {
            emitter
                .writer
                .write(&format!("{}(&(", super::exact_int::helper(&DEC_FMT_LIST)?));
            emitter.expr(arg)?;
            emitter.writer.write("))");
        }
        Some(FaberDisplayArg::ListShow) => {
            let Some(ty) = arg.ty.map(|ty| emitter.types.peel_access_marker(ty).1) else {
                return emitter.expr(arg);
            };
            if let Some(def_id) = super::lazy_const_set_def(emitter.codegen, emitter.types, arg) {
                let template = crate::show::show_member_with_shared_collections(
                    ty,
                    "@ARG@",
                    emitter.types,
                    emitter.codegen.display_tokens(),
                    false,
                );
                let (head, tail) = template.split_once("@ARG@").unwrap_or((&template, ""));
                emitter.writer.write(head);
                emitter.writer.write("&");
                super::write_borrowed_lazy_const_set(emitter, def_id);
                emitter.writer.write(tail);
            } else {
                let template = crate::show::show_member_with_shared_collections(
                    ty,
                    "@ARG@",
                    emitter.types,
                    emitter.codegen.display_tokens(),
                    emitter.codegen.uses_shared_collection_handles(),
                );
                write_template_arg(emitter, arg, &template, true)?;
            }
        }
        Some(FaberDisplayArg::TensorFlat) => {
            let Some(ty) = arg.ty.map(|ty| emitter.types.peel_access_marker(ty).1) else {
                return emitter.expr(arg);
            };
            let template = crate::show::tensor_flat_template(
                ty,
                "@ARG@",
                emitter.types,
                emitter.codegen.display_tokens(),
            );
            write_template_arg(emitter, arg, &template, false)?;
        }
        Some(FaberDisplayArg::Bits(width)) => {
            let template = crate::show::bits_hex_template(width, "@ARG@");
            write_template_arg(emitter, arg, &template, false)?;
        }
        Some(FaberDisplayArg::OptionDecimal) => {
            let helper = token_helper(emitter, &DEC_FMT_OPTION, &DEC_FMT_OPTION_WITH)?;
            emitter.writer.write(&format!("{helper}("));
            emitter.expr(arg)?;
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::Ascii) => {
            emitter
                .writer
                .write(&super::exact_int::helper(&DISPLAY_TEXT_PAYLOAD)?);
            emitter.writer.write("((");
            // The narrowed receiver is a `&mut Ascii`/`&Ascii` reborrow (or
            // owned `Ascii`); `.as_ref()` yields the `&str` payload for all
            // three via `Ascii: AsRef<str>`.
            write_format_arg_receiver(emitter, arg, false)?;
            emitter.writer.write(").as_ref())");
        }
        Some(FaberDisplayArg::Boolean) => {
            let helper = token_helper(emitter, &DISPLAY_BIVALENS, &DISPLAY_BIVALENS_WITH)?;
            emitter.writer.write(&format!("{helper}("));
            write_format_arg_receiver(emitter, arg, true)?;
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::Float) => {
            emitter
                .writer
                .write(&super::exact_int::helper(&DISPLAY_FRACTUS)?);
            emitter.writer.write("(");
            write_format_arg_receiver(emitter, arg, true)?;
            emitter.writer.write(")");
        }
        Some(FaberDisplayArg::None) => {
            let helper =
                token_helper(emitter, &DISPLAY_OPTION_VACUUM, &DISPLAY_OPTION_VACUUM_WITH)?;
            emitter.writer.write(&helper);
            if matches!(arg.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
                emitter.writer.write("::<()>");
            }
            emitter.writer.write("(");
            emitter.expr(arg)?;
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::OptionDisplay) => {
            let helper = token_helper(emitter, &DISPLAY_OPTION, &DISPLAY_OPTION_WITH)?;
            emitter.writer.write(&format!("{helper}(("));
            emitter.expr(arg)?;
            emitter.writer.write(").as_ref()");
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::OptionBoolean) => {
            let helper = token_helper(
                emitter,
                &DISPLAY_OPTION_BIVALENS,
                &DISPLAY_OPTION_BIVALENS_WITH,
            )?;
            emitter.writer.write(&format!("{helper}("));
            emitter.expr(arg)?;
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::OptionFloat) => {
            let helper = token_helper(
                emitter,
                &DISPLAY_OPTION_FRACTUS,
                &DISPLAY_OPTION_FRACTUS_WITH,
            )?;
            emitter.writer.write(&format!("{helper}("));
            emitter.expr(arg)?;
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::OptionShow(inner)) => {
            let shown = crate::show::show_member_with_shared_collections(
                inner,
                "__v0",
                emitter.types,
                emitter.codegen.display_tokens(),
                emitter.codegen.uses_shared_collection_handles(),
            );
            emitter.writer.write("match &(");
            emitter.expr(arg)?;
            emitter.writer.write(") { Some(__v0) => ");
            emitter.writer.write(&shown);
            emitter.writer.write(", None => ");
            emitter.writer.write(&crate::display_tokens::literal(
                &emitter.codegen.display_tokens().none,
            ));
            emitter.writer.write(".to_owned() }");
        }
        Some(FaberDisplayArg::OptionUnit) => {
            let helper =
                token_helper(emitter, &DISPLAY_OPTION_VACUUM, &DISPLAY_OPTION_VACUUM_WITH)?;
            emitter.writer.write(&format!("{helper}("));
            emitter.expr(arg)?;
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::ValueUnion) => {
            let helper = token_helper(emitter, &DISPLAY_VALOR, &DISPLAY_VALOR_WITH)?;
            emitter.writer.write(&format!("{helper}(&("));
            emitter.expr(arg)?;
            emitter.writer.write(")");
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::Json) => {
            let helper = token_helper(emitter, &DISPLAY_VALOR, &DISPLAY_VALOR_WITH)?;
            emitter.writer.write(&format!("{helper}(("));
            emitter.expr(arg)?;
            emitter.writer.write(").as_valor()");
            write_token_call_close(emitter)?;
        }
        Some(FaberDisplayArg::DynamicComposite) => {
            // Printing reads the collection; the lift takes a clone, not the binding.
            let helper = token_helper(emitter, &DISPLAY_VALOR, &DISPLAY_VALOR_WITH)?;
            emitter
                .writer
                .write(&format!("{helper}(&faber::Valor::from(("));
            emitter.expr(arg)?;
            emitter.writer.write(").clone())");
            write_token_call_close(emitter)?;
        }
        None if option_storing_binding(arg, emitter).is_some() => {
            // Option-storing bindings keep their non-null core as the HIR
            // type, so a non-display interpolation reaches this arm with
            // `Option<&mut T>` / `Option<&T>` / `Option<T>` storage. Optional
            // `in` storage (`Option<&mut T>`) has no `Clone` bound; the
            // interpolated value must stay a `&mut T` reborrow instead of an
            // owned clone (CG2-R06, Rust E0599) — same suffix as the R06
            // narrowed-use sites.
            write_format_arg_receiver(emitter, arg, false)?;
        }
        None if formatted_wide_power(emitter, arg).is_some() => {
            if let Some((bits, signed, base, exponent)) = formatted_wide_power(emitter, arg) {
                let helper =
                    super::exact_int::helper(&radix_codegen_shared::runtime_api::EXACT_POW_WIDE)?;
                emitter
                    .writer
                    .write(&format!("{helper}::<{}>(", usize::from(bits).div_ceil(64)));
                super::exact_int::write_exact(emitter, base, false)?;
                emitter.writer.write(", ");
                super::exact_int::write_exact(emitter, exponent, false)?;
                emitter.writer.write(&format!(", {bits}, {signed})"));
            }
        }
        None if super::exact_int::needs_magnus_tree(emitter, arg)
            && let Some(width) = super::exact_int::integer_width(arg, emitter.types) =>
        {
            let Some(limbs) = super::exact_int::fixed_tree_limbs(emitter, arg, width)? else {
                return Err(super::exact_int::wide_precision_error(width));
            };
            super::exact_int::write_fixed_tree(emitter, arg, width, limbs)?;
        }
        None if super::exact_int::is_exact_computation(emitter, arg) => {
            // An integer computation formats its exact value: at the 64-bit
            // cap it may exceed its own type (`i64::MAX + 1`), and printing
            // stores nothing (d11-6 ruling 2).
            super::exact_int::write_exact(emitter, arg, false)?;
        }
        None if matches!(arg.kind, HirExpressionKind::Path(_))
            && super::exact_int::integer_width(arg, emitter.types).is_some_and(|width| {
                width
                    .int_bit_width()
                    .is_some_and(|bits| bits == 256 || bits == 512)
            }) =>
        {
            emitter.wide_local_path(arg)?
        }
        None => emitter.expr(arg)?,
    }
    Ok(())
}

pub(super) fn generate_scriptum_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    template: Symbol,
    args: &[HirExpression],
) -> Result<(), CodegenError> {
    let decoded = super::literal::decoded_text_payload(emitter.codegen, template);
    let mut builder = FormatPlanBuilder::default();
    append_template_pieces(&mut builder, emitter, &decoded, args)?;
    let plan = finalize_format_plan(builder);
    if plan.positional.is_empty() && !plan.had_slots {
        // Fully literal template: `format!("lit")` is `clippy::useless_format`.
        if plan.format.is_empty() {
            emitter.writer.write("String::new()");
        } else {
            let literal = unescape_format_literal_braces(&plan.format);
            emitter.writer.write("\"");
            emitter.writer.write(&literal);
            emitter.writer.write("\".to_owned()");
        }
        return Ok(());
    }
    if let Some((arg, name)) = &plan.single_inline
        && arg_is_text(arg, emitter.types)
    {
        // `format!("{x}")` over a `textus` binding is a useless copy;
        // the bare binding would move a local the source still owns.
        emitter.writer.write(name);
        emitter.writer.write(".clone()");
        return Ok(());
    }
    if plan.single_display_slot && plan.positional.len() == 1 {
        let arg = plan.positional[0];
        if arg_is_text(arg, emitter.types) && !matches!(arg.kind, HirExpressionKind::Path(..)) {
            // Rvalue (call/method result): `format!("{}", expr)` is a
            // useless copy of an already-`String` value.
            generate_format_arg_expr(emitter, arg)?;
            return Ok(());
        }
    }
    emitter.writer.write("format!(\"");
    emitter.writer.write(&plan.format);
    emitter.writer.write("\"");
    for arg in plan.positional {
        emitter.writer.write(", ");
        generate_format_arg_expr(emitter, arg)?;
    }
    emitter.writer.write(")");
    Ok(())
}

#[cfg(test)]
#[path = "format_test.rs"]
mod tests;
