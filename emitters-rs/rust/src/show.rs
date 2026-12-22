//! Type-directed display of composite members (D2.8).
//!
//! A composite prints its construction literal and a scalar prints its value:
//! inside a `genus`, a `discretio` variant or a `lista`, text is quoted, a
//! `bivalens` is `verum`/`falsum`, an absent option is `nihil` and a present
//! one is its bare value (Faber has no `Some`), and a decimal or float prints
//! in its Faber form. Rust's `Debug` gets none of that right, so a member whose
//! type needs it is shown through a generated `String` expression; every
//! other member keeps `{:?}`.
//!
//! Generated expressions take a reference: `x` is a `&T` for a member of type
//! `T`.

use radix_codegen_shared::runtime_api::{
    DEC_FMT, DEC_OF, DISPLAY_BIVALENS, DISPLAY_FRACTUS, TRAP_OK_STATIC,
};
use radix_codegen_shared::runtime_api::{Namespace, RuntimeItem, RuntimeKind};
use radix_types::{Primitive, Type, TypeId, TypeTable};

use radix_codegen_shared::names::DisplayTokens;
use radix_codegen_shared::unsupported::Target;

use crate::display_tokens::{is_latin, literal, template_body};
use crate::runtime_spelling::runtime_helper;
use crate::type_shape::{optional_value_type, type_from_id};

/// `display.set` of the Rust runtime (`faber::display::set`): a set as
/// `[a, b]` through an element renderer, in the set's own iteration order.
const DISPLAY_SET: RuntimeItem = RuntimeItem {
    ns: Namespace::Display,
    name: "set",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};

/// The payload of a member carried as a Rust `Option<T>`.
///
/// Only a real `Type::Option` renders as `Option<T>`. A nullable union
/// (`T ∪ nihil` built directly as a union, as the compiler-owned `scrinium`
/// fields are) renders as the dynamic `faber::Valor` carrier — which has no
/// `Some`/`None` to match on — so it is not an option here.
fn carried_option_inner(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    match type_from_id(ty, types) {
        Type::Option(inner) => Some(inner),
        _ => None,
    }
}

/// Whether `ty` is a nullable union, carried as `faber::Valor` in Rust.
fn is_value_carried_nullable(ty: TypeId, types: &TypeTable) -> bool {
    carried_option_inner(ty, types).is_none() && optional_value_type(ty, types).is_some()
}

/// One member of a construction literal: the format slot and its argument.
pub(crate) struct MemberFormat {
    /// `{:?}` when Rust's `Debug` already prints the member correctly, `{}`
    /// when `arg` is a generated `String` expression.
    pub(crate) slot: &'static str,
    pub(crate) arg: String,
}

/// Whether showing a member of type `ty` inside a composite differs from
/// Rust's `Debug` output.
pub(crate) fn composite_needs_show(ty: TypeId, types: &TypeTable) -> bool {
    if carried_option_inner(ty, types).is_some() {
        return true;
    }
    match type_from_id(ty, types) {
        Type::Primitive(Primitive::Bool | Primitive::Float | Primitive::Ascii)
        // A raw-bits value prints as full-width hex, not `Debug` decimal.
        | Type::Bits(_)
        | Type::BoundedAscii { .. }
        | Type::BoundedString { .. }
        | Type::SizedNumeric(Primitive::Float, _)
        // `ListaN`'s own `Debug` is a struct dump (`ListaN { n, len, items }`),
        // not the list a `lista<T, magnitudo N>` prints as, so it is always shown.
        | Type::BoundedArray { .. }
        // `HashSet`'s `Debug` is `{a, b}`; a set prints in list shape.
        | Type::Set(_)
        // `Fenestra`'s `Debug` is a struct dump; a queue or a stack prints
        // its carrier as a list.
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. }
        // The `iuncta` head differs from Rust's `(a, b)` Debug for every
        // element type.
        | Type::Tuple(_) => true,
        Type::SizedNumeric(Primitive::Int, width) => width.is_decimal() || width.is_unbounded(),
        Type::Array(element) | Type::RangedArray { element, .. } => {
            composite_needs_show(element, types)
        }
        // A fixed `vector` or `matrix` is a Rust array; a lane that shows
        // differently from `Debug` (a `bivalens` word, a Faber float, a
        // decimal) needs the same per-lane display a list gets.
        Type::Vector(element, _) | Type::Matrix(element, _) => {
            composite_needs_show(element, types)
        }
        Type::Map(key, value) => {
            composite_needs_show(key, types) || composite_needs_show(value, types)
        }
        _ => false,
    }
}

/// How to show a member of type `ty`. `place` is the member expression: a
/// place of type `T`, or a `&T` binding when `is_ref`. A sponte field carries
/// its value as `Option<T>`.
#[cfg(test)]
pub(crate) fn member_format(
    ty: TypeId,
    sponte: bool,
    place: &str,
    is_ref: bool,
    types: &TypeTable,
    tokens: &DisplayTokens,
) -> MemberFormat {
    member_format_with_shared_collections(ty, sponte, place, is_ref, types, tokens, false)
}

/// Like [`member_format`], for declaration members whose collection fields
/// use shared `Rc<RefCell<_>>` carriers.
pub(crate) fn member_format_with_shared_collections(
    ty: TypeId,
    sponte: bool,
    place: &str,
    is_ref: bool,
    types: &TypeTable,
    tokens: &DisplayTokens,
    shared_collections: bool,
) -> MemberFormat {
    // A nullable union is a `Valor` slot whether or not the field is `sponte`
    // (no extra `Option` wrapper is added), and `Valor` keeps its `Debug`.
    let optional = carried_option_inner(ty, types).is_some();
    if is_value_carried_nullable(ty, types)
        || ((optional || !sponte) && !composite_needs_show(ty, types))
    {
        return MemberFormat {
            slot: "{:?}",
            arg: place.to_owned(),
        };
    }
    let x = if is_ref {
        place.to_owned()
    } else {
        format!("&{place}")
    };
    let arg = if sponte && !optional {
        show_option(ty, &x, 0, types, tokens, shared_collections)
    } else {
        show(ty, &x, 0, types, tokens, shared_collections)
    };
    MemberFormat { slot: "{}", arg }
}

/// A Rust `String` expression showing `x` (a `&T`, `T` being `ty`) as a
/// composite member.
#[cfg(test)]
pub(crate) fn show_member(
    ty: TypeId,
    x: &str,
    types: &TypeTable,
    tokens: &DisplayTokens,
) -> String {
    show_member_with_shared_collections(ty, x, types, tokens, false)
}

/// Type-directed display where collection values use shared Rust carriers.
pub(crate) fn show_member_with_shared_collections(
    ty: TypeId,
    x: &str,
    types: &TypeTable,
    tokens: &DisplayTokens,
    shared_collections: bool,
) -> String {
    show(ty, x, 0, types, tokens, shared_collections)
}

/// A Rust `String` expression showing the tensor `x` (a tensor place, not a
/// reference) as its flat row-major values, `[a, b, ..]`, each element shown
/// through [`show`]. Non-tensor types fall back to `{:?}`.
pub(crate) fn tensor_flat_template(
    ty: TypeId,
    x: &str,
    types: &TypeTable,
    tokens: &DisplayTokens,
) -> String {
    let Type::Tensor(element, _) = type_from_id(ty, types) else {
        return format!("format!(\"{{:?}}\", &{x})");
    };
    let shown = show(element, "__e0", 1, types, tokens, false);
    let flat = format!("{x}{}", crate::types::packed_planata(element, types));
    let flat = format!("{}({flat})", runtime_helper(&TRAP_OK_STATIC));
    format!(
        "format!(\"[{{}}]\", {flat}.iter().map(|__e0| {shown}).collect::<Vec<String>>().join(\", \"))"
    )
}

/// A Rust `String` expression showing the raw-bits value `value` as hex at
/// the type's full width: `0x7f` for a `b8`, `0x007f` for a `b16`, and so on.
pub(crate) fn bits_hex_template(width: radix_types::BitsWidth, value: &str) -> String {
    let digits = width.bits() / 4;
    format!("format!(\"0x{{:0{digits}x}}\", {value})")
}

fn show(
    ty: TypeId,
    x: &str,
    depth: usize,
    types: &TypeTable,
    tokens: &DisplayTokens,
    shared_collections: bool,
) -> String {
    if let Some(inner) = carried_option_inner(ty, types) {
        return show_option(inner, x, depth, types, tokens, shared_collections);
    }
    match type_from_id(ty, types) {
        Type::Primitive(Primitive::Bool) if is_latin(tokens) => {
            format!("{}(*{x}).to_owned()", runtime_helper(&DISPLAY_BIVALENS))
        }
        Type::Primitive(Primitive::Bool) => format!(
            "(if *{x} {{ {} }} else {{ {} }}).to_owned()",
            literal(&tokens.true_),
            literal(&tokens.false_)
        ),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            format!("{}(*{x})", runtime_helper(&DISPLAY_FRACTUS))
        }
        Type::Bits(width) => bits_hex_template(width, &format!("*{x}")),
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            format!(
                "{}({}(*{x}))",
                runtime_helper(&DEC_FMT),
                runtime_helper(&DEC_OF)
            )
        }
        // `Magnus` has Display (the digits) but a struct-dump Debug.
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            format!("{x}.to_string()")
        }
        // Every `ascii` / `ascii<N>` (D10.5: `ascii<1>` is text, not the char
        // type) prints double-quoted; only a `char` prints single-quoted.
        Type::Primitive(Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => format!("format!(\"{{:?}}\", {x}.to_string())"),
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
            if composite_needs_show(element, types) =>
        {
            let item = format!("__e{depth}");
            let shown = show(element, &item, depth + 1, types, tokens, shared_collections);
            format!(
                "format!(\"[{{}}]\", {x}.iter().map(|{item}| {shown}).collect::<Vec<String>>().join(\", \"))"
            )
        }
        Type::BoundedArray { .. } => format!("format!(\"{{:?}}\", &({x})[..])"),
        Type::BoundedBytes { .. } => {
            let item = format!("__e{depth}");
            let shown = bits_hex_template(radix_types::BitsWidth::B8, &format!("*{item}"));
            format!(
                "format!(\"[{{}}]\", {x}.iter().map(|{item}| {shown}).collect::<Vec<String>>().join(\", \"))"
            )
        }
        // A printed `vector` shows its lanes like a list: the runner prints
        // `[verum, falsum]` for a `vector<bivalens>`, while the array's own
        // `Debug` would print Rust's `true`/`false`.
        Type::Vector(element, _) if composite_needs_show(element, types) => {
            let item = format!("__e{depth}");
            let shown = show(element, &item, depth + 1, types, tokens, shared_collections);
            format!(
                "format!(\"[{{}}]\", {x}.iter().map(|{item}| {shown}).collect::<Vec<String>>().join(\", \"))"
            )
        }
        // A matrix prints one list per row, each cell through [`show`].
        Type::Matrix(element, _) if composite_needs_show(element, types) => {
            let row = format!("__r{depth}");
            let cell = format!("__e{}", depth + 1);
            let shown = show(element, &cell, depth + 2, types, tokens, shared_collections);
            format!(
                "format!(\"[{{}}]\", {x}.iter().map(|{row}| format!(\"[{{}}]\", {row}.iter().map(|{cell}| {shown}).collect::<Vec<String>>().join(\", \"))).collect::<Vec<String>>().join(\", \"))"
            )
        }
        // A queue or a stack prints in list shape through its carrier: the
        // carrier order prints, not the disciplina (`Fenestra`'s own `Debug`
        // is a struct dump).
        Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. }
            if composite_needs_show(element, types) =>
        {
            let item = format!("__e{depth}");
            let shown = show(element, &item, depth + 1, types, tokens, shared_collections);
            format!(
                "format!(\"[{{}}]\", {x}.iter().map(|{item}| {shown}).collect::<Vec<String>>().join(\", \"))"
            )
        }
        Type::Queue(_) | Type::Stack(_) | Type::BoundedQueue { .. } | Type::BoundedStack { .. } => {
            format!("format!(\"{{:?}}\", {x}.to_vec())")
        }
        // A set prints in list shape through the runtime helper, each element
        // as a list renders it; iteration order is the `HashSet`'s own.
        Type::Set(element) => {
            let item = format!("__e{depth}");
            let shown = show(element, &item, depth + 1, types, tokens, shared_collections);
            let items = if shared_collections {
                format!("&*(*({x})).borrow()")
            } else {
                format!("({x}).iter()")
            };
            format!(
                "{}({items}, |{item}| {shown})",
                runtime_helper(&DISPLAY_SET)
            )
        }
        Type::Map(key, value) => {
            let (key_item, value_item) = (format!("__k{depth}"), format!("__e{depth}"));
            let shown_key = show(key, &key_item, depth + 1, types, tokens, shared_collections);
            let shown_value = show(
                value,
                &value_item,
                depth + 1,
                types,
                tokens,
                shared_collections,
            );
            let items = if shared_collections {
                format!("(*({x})).borrow().iter()")
            } else {
                format!("({x}).iter()")
            };
            format!(
                "format!(\"{{{{{{}}}}}}\", {items}.map(|({key_item}, {value_item})| format!(\"{{}}: {{}}\", {shown_key}, {shown_value})).collect::<Vec<String>>().join(\", \"))"
            )
        }
        // A tuple prints `iuncta [a, b]`, each element through `show()`.
        Type::Tuple(parts) => {
            let names: Vec<String> = (0..parts.len())
                .map(|i| format!("__t{depth}x{i}"))
                .collect();
            let shown: Vec<String> = parts
                .iter()
                .zip(&names)
                .map(|(part, name)| show(*part, name, depth + 1, types, tokens, shared_collections))
                .collect();
            let slots = vec!["{}"; parts.len()].join(", ");
            let mut args = String::new();
            for s in &shown {
                args.push_str(", ");
                args.push_str(s);
            }
            let head = template_body(&tokens.tuple);
            format!(
                "match {x} {{ ({},) => format!(\"{head} [{slots}]\"{args}) }}",
                names.join(", ")
            )
        }
        _ => format!("format!(\"{{:?}}\", {x})"),
    }
}

fn show_option(
    inner: TypeId,
    x: &str,
    depth: usize,
    types: &TypeTable,
    tokens: &DisplayTokens,
    shared_collections: bool,
) -> String {
    let value = format!("__v{depth}");
    let shown = show(inner, &value, depth + 1, types, tokens, shared_collections);
    format!(
        "match {x} {{ Some({value}) => {shown}, None => {}.to_owned() }}",
        literal(&tokens.none)
    )
}

#[cfg(test)]
#[path = "show_test.rs"]
mod show_test;
