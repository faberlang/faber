//! Value display and text conversion (D2.6, D2.8, py11).
//!
//! `print`, string interpolation and `↦ textus` render a value the way the
//! MIR runner does: `verum`/`falsum`, `nihil`, floats without exponent
//! (`N.0` when whole), a `lista` as `[a, b]`, a `genus` as its construction
//! literal `Pulsus { x = 1, y = "hello" }` (declaration order, `=`, string
//! fields quoted) and a `discretio` variant qualified as
//! `Node.Variant { x = 1 }` (`Node.Finis` with no fields, as every member of
//! an all-unit `discretio` or an `ordo`). Statically typed scalars lower
//! inline; every other type goes through one dynamic `_faber_show` helper so
//! nested values follow the same rule: text inside a composite is quoted.

use crate::PythonCodegen;
use crate::arith::{Display, display_kind, write_display};
use crate::expr::generate_expr;
use crate::types::is_fractus;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirModule};
use radix_types::{Primitive, Type};

/// Which display helpers a unit needs.
#[derive(Default, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct Uses {
    float_text: bool,
    float_str: bool,
    pub(crate) show: bool,
    repr: bool,
    /// An enum member has no payload: its class object prints like an
    /// instance does (`Color.Red` is used as a class-valued constant).
    unit_meta: bool,
}

impl Uses {
    pub(crate) fn note_display(&mut self, display: Display) {
        match display {
            Display::Float => self.float_text = true,
            Display::Dynamic => {
                self.show = true;
                self.float_text = true;
            }
            _ => {}
        }
    }

    /// The value display leans on the float and composite display helpers.
    pub(crate) fn note_valor_show(&mut self) {
        self.show = true;
        self.float_text = true;
    }
}

/// Which display helpers any print, interpolation or conversion in the unit
/// needs; a unit declaring a `genus` or `discretio` always needs the
/// construction-literal `__repr__`.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> Uses {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        uses: Uses,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::FormatCall(_, args) => {
                    for arg in args {
                        if let Some(display) = display_kind(self.codegen, arg) {
                            self.uses.note_display(display);
                        }
                    }
                }
                _ => {
                    if let Some(source) = crate::convert::text_source(self.codegen, expr)
                        && source.ty.is_some_and(|ty| is_fractus(self.codegen, ty))
                        && !matches!(display_kind(self.codegen, source), Some(Display::F32))
                    {
                        self.uses.float_str = true;
                    }
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        uses: Uses::default(),
    };
    finder.visit_program(hir);
    let mut uses = finder.uses;
    if hir
        .items
        .iter()
        .any(|item| matches!(item.kind, HirItemKind::Struct(_) | HirItemKind::Enum(_)))
    {
        uses.repr = true;
        uses.show = true;
        uses.float_text = true;
    }
    uses.unit_meta = hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Enum(enum_item) => enum_item
            .variants
            .iter()
            .any(|variant| enum_item.commune_fields.is_empty() && variant.fields.is_empty()),
        _ => false,
    });
    uses.float_text |= uses.show;
    uses
}

/// Whether the type needs the dynamic `_faber_show` (a container or a
/// user type whose display depends on the runtime value).
pub(crate) fn is_dynamic(codegen: &PythonCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        codegen.types.get(crate::arith::peel(codegen, ty)),
        Type::Struct(_)
            | Type::Record(_)
            | Type::BoundedBytes { .. }
            | Type::Enum(_)
            | Type::Bits(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Vector(..)
            | Type::Matrix(..)
            | Type::Tensor(..)
            | Type::Option(_)
            | Type::Tuple(_)
            | Type::Set(_)
            | Type::Map(_, _)
            | Type::Range(_, _)
            | Type::Primitive(Primitive::None | Primitive::Value)
    )
}

/// The static display hint of a type, as Python tuple text, or `None` when
/// nothing inside the type needs one. A decimal is a bare `int` at run time,
/// so only the static type can tell `_faber_show` to print it as a decimal.
/// The hint is structural: `("d",)` a decimal, `("l", h)` a list of `h`,
/// `("o", h)` an option of `h`, `("m", h)` a map whose values carry `h` (a
/// set shares `("l", h)`, since it shows list-shaped), `("t", h, ...)` a
/// tuple (`None` for an element that needs no hint). A tuple always carries
/// its hint: Python's `tuple` is
/// the only runtime tell, and the display shape `iuncta [a, b]` is the same
/// whether or not an element needs a hint of its own. A genus or variant never
/// carries a hint here: its fields show through `__repr__`.
pub(crate) fn display_hint(codegen: &PythonCodegen<'_>, ty: radix_types::TypeId) -> Option<String> {
    match codegen.types.get(crate::arith::peel(codegen, ty)) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            Some("(\"d\",)".to_owned())
        }
        // An `f32` lane shows the shortest text that round-trips at its own
        // width, the way a scalar `f32` does.
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => {
            Some("(\"f\",)".to_owned())
        }
        // A single-scalar `string[1]`/`ascii[1]` is a one-character `str` at
        // run time; inside a composite it shows single-quoted where a `textus`
        // shows double-quoted.
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(
                codegen.types.get_index(*capacity),
                radix_types::IndexExpr::Literal(1)
            ) =>
        {
            Some("(\"c\",)".to_owned())
        }
        // A raw-bits value shows as zero-padded hex at its own width.
        Type::Bits(width) => Some(format!("(\"x\", {})", width.bits())),
        Type::Record(fields) => {
            let mut entries = Vec::new();
            let mut labels = Vec::new();
            for (name, field_ty) in fields {
                let hint = display_hint(codegen, *field_ty).unwrap_or_else(|| "None".to_owned());
                let emitted = codegen.resolve_ident(*name);
                entries.push(format!("\"{emitted}\": {hint}"));
                let source = codegen.resolve_symbol(*name);
                if emitted != source {
                    labels.push(format!("\"{emitted}\": \"{source}\""));
                }
            }
            Some(format!(
                "(\"s\", {{{}}}, {{{}}})",
                entries.join(", "),
                labels.join(", ")
            ))
        }
        Type::BoundedBytes { .. } => Some("(\"l\", (\"x\", 8))".to_owned()),
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Vector(elem, _)
        | Type::Tensor(elem, _) => {
            display_hint(codegen, *elem).map(|inner| format!("(\"l\", {inner})"))
        }
        // A matrix is a list of rows at run time.
        Type::Matrix(elem, _) => {
            display_hint(codegen, *elem).map(|inner| format!("(\"l\", (\"l\", {inner}))"))
        }
        Type::Option(inner) => {
            display_hint(codegen, *inner).map(|inner| format!("(\"o\", {inner})"))
        }
        // A set shows list-shaped, so it reuses the list hint.
        Type::Set(elem) => display_hint(codegen, *elem).map(|inner| format!("(\"l\", {inner})")),
        Type::Map(_, value) => {
            display_hint(codegen, *value).map(|inner| format!("(\"m\", {inner})"))
        }
        Type::Range(bound, _) => Some(format!(
            "(\"r\", {})",
            display_hint(codegen, *bound).unwrap_or_else(|| "None".to_owned())
        )),
        Type::Tuple(elems) => {
            let hints: Vec<Option<String>> = elems
                .iter()
                .map(|elem| display_hint(codegen, *elem))
                .collect();
            let parts: Vec<String> = hints
                .into_iter()
                .map(|hint| hint.unwrap_or_else(|| "None".to_owned()))
                .collect();
            Some(format!("(\"t\", {})", parts.join(", ")))
        }
        _ => None,
    }
}

/// Emit one expression as its display `str`.
pub(crate) fn write_text(
    codegen: &PythonCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(display) = display_kind(codegen, arg) {
        return write_display(codegen, display, arg, writer);
    }
    let is_text = arg.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Primitive(Primitive::String)
        )
    });
    if is_text {
        generate_expr(codegen, arg, writer)
    } else {
        writer.write("str(");
        generate_expr(codegen, arg, writer)?;
        writer.write(")");
        Ok(())
    }
}

/// A value the emitter may read several times without re-running an effect:
/// a literal, or a path to a binding.
fn is_plain_operand(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
    )
}

/// Emit `"a" + text(x) + "b"` for a `§` template (`§` is the next argument,
/// `§N` the zero-based one).
pub(crate) fn write_scriptum(
    codegen: &PythonCodegen<'_>,
    template: &str,
    args: &[HirExpression],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut pieces: Vec<Result<String, usize>> = Vec::new();
    let mut literal = String::new();
    let mut next = 0usize;
    let mut chars = template.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '§' {
            literal.push(ch);
            continue;
        }
        let mut digits = String::new();
        while let Some(digit) = chars.next_if(char::is_ascii_digit) {
            digits.push(digit);
        }
        let index = if digits.is_empty() {
            let index = next;
            next += 1;
            index
        } else {
            digits.parse::<usize>().unwrap_or(usize::MAX)
        };
        if index >= args.len() {
            return Err(crate::error::unsupported(
                "scriptum",
                "template slot without an argument",
            ));
        }
        if !literal.is_empty() {
            pieces.push(Ok(std::mem::take(&mut literal)));
        }
        pieces.push(Err(index));
    }
    if !literal.is_empty() || pieces.is_empty() {
        pieces.push(Ok(literal));
    }
    // Ruling 2026-10-13: one value may serve several `§N` holes. A plain
    // operand is safe to repeat; a repeated effectful hole is bound on
    // first use so the effect runs once.
    let mut uses = vec![0usize; args.len()];
    for piece in &pieces {
        if let Err(index) = piece {
            uses[*index] += 1;
        }
    }
    let mut bound = vec![false; args.len()];
    writer.write("(");
    for (idx, piece) in pieces.iter().enumerate() {
        if idx > 0 {
            writer.write(" + ");
        }
        match piece {
            Ok(text) => writer.write(&crate::expr::python_string(
                &radix_lexer::string_literal::decode_textus_literal(text),
            )),
            Err(index) => {
                let arg = &args[*index];
                if uses[*index] > 1 && !is_plain_operand(arg) {
                    let name = format!("_faber_s{}", arg.id.0);
                    if bound[*index] {
                        writer.write(&name);
                    } else {
                        writer.write("(");
                        writer.write(&name);
                        writer.write(" := ");
                        write_text(codegen, arg, writer)?;
                        writer.write(")");
                        bound[*index] = true;
                    }
                } else {
                    write_text(codegen, arg, writer)?;
                }
            }
        }
    }
    writer.write(")");
    Ok(())
}

/// Replace the Latin display words a helper line embeds with the module's
/// tokens (the print locale is the code locale). The Latin set is the
/// identity, so Latin output is unchanged.
pub(crate) fn localize_display_words(
    line: &str,
    tokens: &radix_codegen_shared::names::DisplayTokens,
) -> String {
    line.replace("\"nihil\"", &format!("\"{}\"", tokens.none))
        .replace("\"iuncta [\"", &format!("\"{} [\"", tokens.tuple))
        .replace("\"verum\"", &format!("\"{}\"", tokens.true_))
        .replace("\"falsum\"", &format!("\"{}\"", tokens.false_))
}

/// Emit the display helpers `uses` selects.
pub(crate) fn write_helpers(
    writer: &mut CodeWriter,
    uses: Uses,
    tokens: &radix_codegen_shared::names::DisplayTokens,
) {
    if uses.float_text || uses.float_str {
        write_float_str_helper(writer, tokens);
    }
    if uses.float_text {
        write_float_text_helper(writer, tokens);
    }
    if uses.show {
        write_show_helper(writer, tokens);
    }
    if uses.unit_meta {
        write_unit_meta_helper(writer, tokens);
    }
    if uses.repr {
        write_repr_helper(writer, tokens);
    }
}

/// Emit the post-class lines that give a generated class its construction
/// literal display: `Name.__faber_name__`, `.__faber_fields__`, `.__repr__`.
/// `hints` holds one display hint per field (see [`display_hint`]); the
/// `.__faber_hints__` line is written only when a field needs one.
///
/// `unit` marks an enum member with no payload: it prints as its bare
/// qualified name, `Node.Finis`, where a field-less genus keeps `Name {}`.
pub(crate) fn write_class_repr(
    writer: &mut CodeWriter,
    class: &str,
    shown_name: &str,
    fields: &[String],
    labels: &[String],
    hints: &[Option<String>],
    unit: bool,
) {
    writer.writeln(&format!("{class}.__faber_name__ = \"{shown_name}\""));
    let tuple = match fields {
        [] => "()".to_owned(),
        [one] => format!("(\"{one}\",)"),
        many => format!(
            "({})",
            many.iter()
                .map(|name| format!("\"{name}\""))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    writer.writeln(&format!("{class}.__faber_fields__ = {tuple}"));
    // A field renamed to dodge a Python keyword still prints under its own name.
    if labels != fields {
        let shown = fields
            .iter()
            .zip(labels)
            .filter(|(attribute, label)| attribute != label)
            .map(|(attribute, label)| format!("\"{attribute}\": \"{label}\""))
            .collect::<Vec<_>>()
            .join(", ");
        writer.writeln(&format!("{class}.__faber_labels__ = {{{shown}}}"));
    }
    if hints.iter().any(Option::is_some) {
        let parts: Vec<&str> = hints
            .iter()
            .map(|hint| hint.as_deref().unwrap_or("None"))
            .collect();
        let tail = if parts.len() == 1 { "," } else { "" };
        writer.writeln(&format!(
            "{class}.__faber_hints__ = ({}{tail})",
            parts.join(", ")
        ));
    }
    writer.writeln(&format!("{class}.__repr__ = _faber_repr"));
    if unit {
        writer.writeln(&format!("{class}.__faber_unit__ = True"));
    }
}

#[cfg(test)]
#[path = "show_test.rs"]
mod tests;

fn write_float_str_helper(
    writer: &mut CodeWriter,
    tokens: &radix_codegen_shared::names::DisplayTokens,
) {
    for line in [
        "def _faber_float_str(x):",
        "    from decimal import Decimal",
        "    if x != x:",
        "        return \"NaN\"",
        "    if x == float(\"inf\"):",
        "        return \"inf\"",
        "    if x == float(\"-inf\"):",
        "        return \"-inf\"",
        "    text = format(Decimal(repr(x)), \"f\")",
        "    if \".\" in text:",
        "        text = text.rstrip(\"0\").rstrip(\".\")",
        "    return text",
    ] {
        writer.writeln(&localize_display_words(line, tokens));
    }
    writer.newline();
}

fn write_float_text_helper(
    writer: &mut CodeWriter,
    tokens: &radix_codegen_shared::names::DisplayTokens,
) {
    for line in [
        "def _faber_float_text(x):",
        "    import math",
        "    if x == x and x not in (float(\"inf\"), float(\"-inf\")) and math.floor(x) == x:",
        "        return \"%.1f\" % x",
        "    return _faber_float_str(x)",
    ] {
        writer.writeln(&localize_display_words(line, tokens));
    }
    writer.newline();
}

fn write_show_helper(writer: &mut CodeWriter, tokens: &radix_codegen_shared::names::DisplayTokens) {
    for line in [
        "def _faber_show_key(key):",
        "    if key is True:",
        "        return \"verum\"",
        "    if key is False:",
        "        return \"falsum\"",
        "    if key is None:",
        "        return \"nihil\"",
        "    if isinstance(key, str):",
        "        return \"\\\"\" + key + \"\\\"\"",
        "    if isinstance(key, tuple):",
        "        return \",\".join(_faber_show_tuple_key(part) for part in key)",
        "    return str(key)",
        "",
        "def _faber_show_tuple_key(part):",
        "    if part is True:",
        "        return \"verum\"",
        "    if part is False:",
        "        return \"falsum\"",
        "    if part is None:",
        "        return \"\"",
        "    if isinstance(part, tuple):",
        "        return \",\".join(_faber_show_tuple_key(inner) for inner in part)",
        "    return str(part)",
        "def _faber_show(value, quote=False, hint=None):",
        "    if value is None:",
        "        return \"nihil\"",
        "    if hint is not None:",
        "        kind = hint[0]",
        "        if kind == \"c\":",
        "            if not quote:",
        "                return value",
        "            escaped = value.replace(\"\\\\\", \"\\\\\\\\\").replace(\"'\", \"\\\\'\").replace(\"\\n\", \"\\\\n\").replace(\"\\r\", \"\\\\r\").replace(\"\\t\", \"\\\\t\")",
        "            return \"'\" + escaped + \"'\"",
        "        if kind == \"x\":",
        "            return \"0x\" + format(value, \"0\" + str(hint[1] // 4) + \"x\")",
        "        if kind == \"d\":",
        "            return _faber_dec_fmt((value, 8))",
        "        if kind == \"f\":",
        "            return _faber_f32_text(value)",
        "        if kind == \"l\":",
        "            items = value.flatten() if type(value).__name__ == \"_FaberTensor\" else value",
        "            return \"[\" + \", \".join(_faber_show(item, True, hint[1]) for item in items) + \"]\"",
        "        if kind == \"o\":",
        "            return _faber_show(value, quote, hint[1])",
        "        if kind == \"s\":",
        "            return \"{ \" + \", \".join(hint[2].get(name, name) + \" = \" + _faber_show(item, True, hint[1].get(name)) for name, item in vars(value).items()) + \" }\"",
        "        if kind == \"m\":",
        "            return \"{\" + \", \".join(_faber_show_key(key) + \": \" + _faber_show(item, True, hint[1]) for key, item in value.items()) + \"}\"",
        "        if kind == \"r\":",
        "            start = _faber_show(value[0], False, hint[1])",
        "            end = _faber_show(value[1], False, hint[1])",
        "            text = start + (\"…\" if value[2] else \"‥\") + end",
        "            if len(value) > 3 and (len(value) <= 4 or value[3] != 1):",
        "                text += \" per \" + _faber_show(value[3])",
        "            return text",
        "        return \"iuncta [\" + \", \".join(_faber_show(item, True, item_hint) for item, item_hint in zip(value, hint[1:])) + \"]\"",
        "    if value is True:",
        "        return \"verum\"",
        "    if value is False:",
        "        return \"falsum\"",
        "    if isinstance(value, str):",
        "        import json",
        "        return json.dumps(value, ensure_ascii=False) if quote else value",
        "    if isinstance(value, float):",
        "        return _faber_float_text(value)",
        "    if type(value).__name__ == \"_FaberTensor\":",
        "        return \"[\" + \", \".join(_faber_show(item, True) for item in value.flatten()) + \"]\"",
        "    if isinstance(value, list):",
        "        return \"[\" + \", \".join(_faber_show(item, True) for item in value) + \"]\"",
        "    if isinstance(value, (set, frozenset)):",
        "        return \"[\" + \", \".join(_faber_show(item, True) for item in value) + \"]\"",
        "    if isinstance(value, dict):",
        "        return \"{\" + \", \".join(_faber_show_key(key) + \": \" + _faber_show(item, True) for key, item in value.items()) + \"}\"",
        "    if isinstance(value, tuple):",
        "        return \"iuncta [\" + \", \".join(_faber_show(item, True) for item in value) + \"]\"",
        "    return str(value)",
    ] {
        writer.writeln(&localize_display_words(line, tokens));
    }
    writer.newline();
}

fn write_unit_meta_helper(
    writer: &mut CodeWriter,
    tokens: &radix_codegen_shared::names::DisplayTokens,
) {
    for line in [
        "class __FaberUnit(type):",
        "    def __repr__(cls):",
        "        return cls.__faber_name__",
    ] {
        writer.writeln(&localize_display_words(line, tokens));
    }
    writer.newline();
}

fn write_repr_helper(writer: &mut CodeWriter, tokens: &radix_codegen_shared::names::DisplayTokens) {
    for line in [
        "def _faber_repr(self):",
        "    hints = getattr(self, \"__faber_hints__\", None) or (None,) * len(self.__faber_fields__)",
        "    labels = getattr(self, \"__faber_labels__\", {})",
        "    fields = \", \".join(",
        "        labels.get(name, name) + \" = \" + _faber_show(getattr(self, name), True, hint)",
        "        for name, hint in zip(self.__faber_fields__, hints)",
        "    )",
        "    if fields:",
        "        return self.__faber_name__ + \" { \" + fields + \" }\"",
        "    if getattr(self, \"__faber_unit__\", False):",
        "        return self.__faber_name__",
        "    return self.__faber_name__ + \" {}\"",
    ] {
        writer.writeln(&localize_display_words(line, tokens));
    }
    writer.newline();
}
