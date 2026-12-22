//! Type-directed display of composite members (D2.8).
//!
//! A composite prints its construction literal and a scalar prints its value:
//! inside a `genus`, a `discretio` variant or a `list`, text, chars and ascii
//! are quoted, an absent option is `nihil`, and a present one is its bare
//! value. The runtime display helper cannot quote (it prints a top-level
//! scalar), so a member whose type needs it renders through an inline TS
//! expression built here; every other member keeps `display.value(x, hint)`.

use crate::expr::{f32_shortest_display, normalize_receiver_type, write_display_hint_for_type};
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::runtime_api::{DEC_FMT, DEC_OF};
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Whether a member of type `ty` needs an inline show expression inside a
/// composite rather than the runtime display helper.
pub(crate) fn needs_member_show(ty: TypeId, codegen: &TsCodegen<'_>) -> bool {
    if let Some(inner) = codegen.types.nullable_inner(ty) {
        return needs_member_show(inner, codegen);
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedAscii { .. }
        | Type::BoundedString { .. }
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        // Every tuple prints under its `iuncta` head, whatever its elements.
        | Type::Tuple(_) => true,
        Type::SizedNumeric(Primitive::Int, width) => width.is_decimal(),
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Set(element)
        | Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _) => {
            needs_member_show(*element, codegen)
        }
        Type::Map(_, value) => map_value_needs_show(*value, codegen),
        // An anonymous record (a `ceteri` rest binding or a `ratio` value)
        // prints its own construction literal, field by field.
        Type::Record(_) => true,
        _ => false,
    }
}

/// Whether a map value needs the inline show. A map value renders exactly as a
/// list element does (typed text quoted, as the runner does), so it needs the
/// show whenever a list element of its type would.
fn map_value_needs_show(value: TypeId, codegen: &TsCodegen<'_>) -> bool {
    needs_member_show(value, codegen)
}

/// Whether a top-level `print` / `§` argument of type `ty` renders through the
/// inline member show. A top-level scalar prints bare (D2.8), so an option
/// qualifies only when its inner type is a decimal or `f32` (the runtime hint
/// cannot see the scale); a list or map qualifies when its elements or values
/// need a member show, with or without an option around it.
pub(crate) fn needs_top_level_member_show(ty: TypeId, codegen: &TsCodegen<'_>) -> bool {
    let (inner, optional) = match codegen.types.nullable_inner(ty) {
        Some(inner) => (inner, true),
        None => (ty, false),
    };
    match normalize_receiver_type(codegen.types.get(inner), codegen) {
        Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::Set(_)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Map(_, _)
        | Type::Tuple(_)
        | Type::Record(_) => needs_member_show(inner, codegen),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => optional,
        Type::SizedNumeric(Primitive::Int, width) => optional && width.is_decimal(),
        _ => false,
    }
}

/// Writes a TS expression showing `access` (of type `ty`) as a composite
/// member. `depth` numbers nested list-element bindings.
pub(crate) fn write_member_show(
    codegen: &TsCodegen<'_>,
    access: &str,
    ty: TypeId,
    depth: usize,
    writer: &mut CodeWriter,
) {
    if let Some(inner) = codegen.types.nullable_inner(ty) {
        writer.write(&format!(
            "({access} === null || {access} === undefined ? {} : ",
            codegen.none_literal()
        ));
        write_member_show(codegen, access, inner, depth, writer);
        writer.write(")");
        return;
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        // Every `ascii` / `ascii<N>` prints double-quoted like a text.
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => {
            writer.write(&format!("JSON.stringify({access})"));
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
            writer.write(&format!("{}({access})", f32_shortest_display(codegen)));
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            writer.write(&format!(
                "{}({}({access}))",
                codegen.runtime_helper(&DEC_FMT),
                codegen.runtime_helper(&DEC_OF)
            ));
        }
        // A set prints in list shape (operator ruling 2026-10-10): its elements
        // render as inside a list, in the set's own iteration order.
        Type::Set(element) if needs_member_show(*element, codegen) => {
            let item = format!("__e{depth}");
            writer.write(&format!(
                "(\"[\" + Array.from({access}).map(({item}: any) => "
            ));
            write_member_show(codegen, &item, *element, depth + 1, writer);
            writer.write(").join(\", \") + \"]\")");
        }
        Type::Array(element) | Type::BoundedArray { element, .. } | Type::Vector(element, _)
            if needs_member_show(*element, codegen) =>
        {
            let item = format!("__e{depth}");
            writer.write(&format!("(\"[\" + {access}.map(({item}: any) => "));
            write_member_show(codegen, &item, *element, depth + 1, writer);
            writer.write(").join(\", \") + \"]\")");
        }
        Type::Tensor(element, _) if needs_member_show(*element, codegen) => {
            let item = format!("__e{depth}");
            writer.write(&format!("(\"[\" + {access}.data.map(({item}: any) => "));
            write_member_show(codegen, &item, *element, depth + 1, writer);
            writer.write(").join(\", \") + \"]\")");
        }
        Type::Matrix(element, _) if needs_member_show(*element, codegen) => {
            let mat = format!("__m{depth}");
            let r = format!("__r{depth}");
            let item = format!("__e{depth}");
            writer.write(&format!(
                "(({mat}: any) => \"[\" + Array.from({{ length: {mat}.shape[0] }}, (_, {r}) => \"[\" + {mat}.data.slice({r} * {mat}.shape[1], ({r} + 1) * {mat}.shape[1]).map(({item}: any) => "
            ));
            write_member_show(codegen, &item, *element, depth + 1, writer);
            writer.write(&format!(
                ").join(\", \") + \"]\").join(\", \") + \"]\")({access})"
            ));
        }
        Type::Tuple(elements) => {
            // `iuncta [a, b]` with each element shown as a composite member;
            // the operand is bound once so it is evaluated a single time.
            let tuple = format!("__t{depth}");
            writer.write(&format!(
                "(({tuple}: any) => \"{} [\" + [",
                codegen.display_tokens().tuple
            ));
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                write_member_show(
                    codegen,
                    &format!("{tuple}[{index}]"),
                    *element,
                    depth + 1,
                    writer,
                );
            }
            writer.write(&format!("].join(\", \") + \"]\")({access})"));
        }
        Type::Record(fields) => write_record_show(codegen, access, fields, depth, writer),
        Type::Map(key, value) if map_value_needs_show(*value, codegen) => {
            // Same entries and key display as `display.map`; the operand
            // is bound once so it is evaluated a single time.
            let display = codegen.display_value();
            let (map, k, v) = (
                format!("__m{depth}"),
                format!("__k{depth}"),
                format!("__v{depth}"),
            );
            writer.write(&format!(
                "(({map}: any) => \"{{\" + (({map} instanceof Map) ? Array.from({map}.entries()) : Object.entries({map})).map(([{k}, {v}]: any) => JSON.stringify({display}({k}, "
            ));
            write_display_hint_for_type(*key, codegen, writer);
            writer.write(&format!("{})) + \": \" + ", codegen.display_tokens_arg()));
            write_member_show(codegen, &v, *value, depth + 1, writer);
            writer.write(&format!(").join(\", \") + \"}}\")({access})"));
        }
        _ => {
            writer.write(&format!("{}({access}, ", codegen.display_value()));
            write_display_hint_for_type(ty, codegen, writer);
            writer.write(&format!("{})", codegen.display_tokens_arg()));
        }
    }
}

/// Render an anonymous record as `{ label = value, ... }`, without a genus
/// name. Fields sort by symbol ID, the construction order the semantic rest
/// initializer uses; the runtime display cannot render a bare object this way.
fn write_record_show(
    codegen: &TsCodegen<'_>,
    access: &str,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
    depth: usize,
    writer: &mut CodeWriter,
) {
    if fields.is_empty() {
        writer.write("\"{}\"");
        return;
    }
    let mut ordered = fields.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|(name, _)| name.0);
    writer.write("\"{ \"");
    for (index, (name, ty)) in ordered.into_iter().enumerate() {
        if index > 0 {
            writer.write(" + \", \"");
        }
        let label = codegen.resolve_symbol(*name);
        writer.write(&format!(" + {label:?} + \" = \" + "));
        write_member_show(
            codegen,
            &format!("{access}.{label}"),
            *ty,
            depth + 1,
            writer,
        );
    }
    writer.write(" + \" }\"");
}

#[cfg(test)]
#[path = "show_test.rs"]
mod tests;
