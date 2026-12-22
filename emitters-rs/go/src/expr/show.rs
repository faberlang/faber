//! Go `print` shapes for `genus` and `discretio` values (D2.8).
//!
//! `print` of a `genus` shows its construction literal, `Pulsus { x = 1, y =
//! "hello" }`: the type name, the fields in declaration order, `=` for a value,
//! text fields quoted, nested genus values by the same rule. A `discretio`
//! variant prints qualified, `Node.Variant { x = 1 }`; a variant with no fields
//! prints `Node.Variant` without braces, as does every member of an all-unit
//! `discretio` or an `ordo`. A genus with no fields prints `Pulsus {}`.
//!
//! Go's own `%v` prints structs as `{1 hello}`, so each local non-generic
//! genus and discretio gets a `faberShow<Name>` function, emitted once per
//! file through [`GoNeeds`](crate::GoNeeds) when a display site reaches the
//! type. A `list` prints in its `[a, b]` form with each element shown as a
//! composite member (text quoted, chars as `'q'`).

use crate::GoCodegen;
use crate::decl::{capitalize, go_function_name};
use crate::expr::literal::generate_display_from_go_value;
use crate::expr::{display_receiver_type, normalize_receiver_type};
use crate::types::type_to_go;
use handroll::FxHashMap;
use radix_codegen_shared::runtime_api::{DISPLAY_LIST, DISPLAY_VALOR};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{DefId, HirItemKind, HirModule};
use radix_lexer::Interner;
use radix_types::{Primitive, Type, TypeId};
/// Compiler-injected frame types: the frame shim owns their Go spelling, so
/// they have no print helper (`generate_item` skips them for the same reason).
fn is_frame_builtin(name: &str) -> bool {
    matches!(name, "sermo" | "meus" | "tuus" | "scrinium" | "status")
}

/// Local genus and non-generic discretio definitions, keyed to their Go type
/// name. A generic genus gets a generic helper (`faberShowBox[T any]`); a
/// generic genus with a contract-bound parameter (a paired pointer parameter in
/// Go), a generic discretio and the compiler-injected frame types keep Go's
/// default rendering.
#[must_use]
pub fn collect_show_defs(hir: &HirModule, interner: &Interner) -> FxHashMap<DefId, String> {
    let mut defs = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt)
                if strukt.type_params.iter().all(|param| {
                    !matches!(
                        param.constraint,
                        radix_hir::HirTypeParamConstraint::Implements(_)
                    )
                }) && !is_frame_builtin(interner.resolve(strukt.name)) =>
            {
                defs.insert(item.def_id, go_function_name(interner.resolve(strukt.name)));
            }
            HirItemKind::Enum(enum_item)
                if enum_item.type_params.is_empty()
                    && !is_frame_builtin(interner.resolve(enum_item.name)) =>
            {
                defs.insert(
                    item.def_id,
                    go_function_name(interner.resolve(enum_item.name)),
                );
            }
            _ => {}
        }
    }
    defs
}

/// The name of the print helper for `def`, when it has one.
pub(crate) fn show_call_name(codegen: &GoCodegen<'_>, def: DefId) -> Option<String> {
    codegen
        .show_type_name(def)
        .map(|name| format!("faberShow{name}"))
}

/// The genus or discretio definition a display of `ty` calls a helper for.
pub(crate) fn show_def_of_type(codegen: &GoCodegen<'_>, ty: TypeId) -> Option<DefId> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Struct(def) | Type::Enum(def) if codegen.show_type_name(*def).is_some() => Some(*def),
        // An instantiated generic genus calls its generic helper.
        Type::Applied(base, _) => match codegen.types.get(*base) {
            Type::Struct(def) if codegen.show_type_name(*def).is_some() => Some(*def),
            _ => None,
        },
        _ => None,
    }
}

/// A Go string expression showing `value` of type `ty` as a member of a
/// composite (a genus or variant literal, or a `list`): text is quoted as in
/// source, a char prints as `'q'`, an absent option is `nihil` and a present
/// one its bare member.
pub(crate) fn show_member(
    codegen: &GoCodegen<'_>,
    value: &str,
    ty: TypeId,
    sponte: bool,
) -> Result<String, CodegenError> {
    if sponte {
        return show_option(codegen, value, ty);
    }
    match display_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Option(inner) => show_option(codegen, value, *inner),
        Type::Array(elem)
        | Type::RangedArray { element: elem, .. }
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::BoundedStack { element: elem, .. } => list_member(codegen, value, *elem),
        // Tensor and vector print as flat lists; matrices preserve their rows.
        Type::Tensor(elem, _) => list_member(codegen, &format!("{value}.Planata()"), *elem),
        Type::Vector(elem, _) => list_member(codegen, &format!("{value}.AdLista()"), *elem),
        Type::Matrix(elem, _) => matrix_display(codegen, value, *elem),
        Type::Map(key, val) => map_display(codegen, value, *key, *val),
        Type::Set(elem) => set_display(codegen, value, *elem),
        Type::Tuple(parts) => tuple_display(codegen, value, parts),
        Type::Record(fields) => record_display(codegen, value, ty, fields),
        Type::Primitive(Primitive::String) => Ok(format!("strconv.Quote({value})")),
        // Every `ascii` / `ascii<N>` (D10.5: `ascii<1>` is text, not the char
        // type) prints double-quoted; only a `littera` is a char.
        Type::Primitive(Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => Ok(format!("strconv.Quote(fmt.Sprint({value}))")),
        // A type parameter has no static type in its generic helper: text is
        // quoted by a runtime check, every other value goes through the
        // dynamic display.
        Type::Param(name) if !matches!(codegen.resolve_symbol(*name), "ignotum" | "quidlibet") => {
            let (callee, extra) = codegen.display_call(&DISPLAY_VALOR)?;
            Ok(format!(
                "func(x any) string {{ if s, ok := x.(string); ok {{ return strconv.Quote(s) }}; return {callee}(x{extra}) }}({value})"
            ))
        }
        _ => {
            if let Some(def) = show_def_of_type(codegen, ty)
                && let Some(call) = show_call_name(codegen, def)
            {
                return Ok(format!("{call}({value})"));
            }
            let mut writer = CodeWriter::new();
            generate_display_from_go_value(value, ty, codegen, &mut writer)?;
            Ok(writer.finish())
        }
    }
}

/// Render a structural record once, using the same field spelling as its
/// carrier. The fields render in label order and `rt.RecordDisplay` presents
/// them in the value's construction order (`FaberFieldOrder`, see
/// [`crate::types::record_field_order`]), which survives binding, return and
/// collection storage because it rides the value.
fn record_display(
    codegen: &GoCodegen<'_>,
    value: &str,
    ty: TypeId,
    fields: &FxHashMap<radix_lexer::Symbol, TypeId>,
) -> Result<String, CodegenError> {
    let mut fields: Vec<_> = fields.iter().collect();
    fields.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let mut rendered = Vec::with_capacity(fields.len());
    for (name, ty) in fields {
        let name = codegen.resolve_symbol(*name);
        let member = show_member(codegen, &format!("record.{}", capitalize(name)), *ty, false)?;
        let label = super::go_source_text_literal(&format!("{name} = "));
        rendered.push(format!("{label} + {member}"));
    }
    let record_go = type_to_go(codegen, ty)?;
    if rendered.is_empty() {
        return Ok(format!(
            "func(record {record_go}) string {{ return \"{{}}\" }}({value})"
        ));
    }
    // `rt.RecordDisplay` is a `faber/rt` display helper outside the canonical
    // helper table; record the display namespace so the file imports it.
    codegen
        .runtime_refs
        .note(radix_codegen_shared::runtime_api::Namespace::Display);
    Ok(format!(
        "func(record {record_go}) string {{ return rt.RecordDisplay(record.{}, []string{{{}}}) }}({value})",
        crate::types::RECORD_ORDER_FIELD,
        rendered.join(", ")
    ))
}

/// Render a matrix as a nested row-major list, using the element renderer
/// chosen from its statically known Faber type.
fn matrix_display(
    codegen: &GoCodegen<'_>,
    value: &str,
    element: TypeId,
) -> Result<String, CodegenError> {
    let element_go = type_to_go(codegen, element)?;
    let element_show = show_member(codegen, "item", element, false)?;
    let list = codegen.rt_helper(&DISPLAY_LIST)?;
    let rows = format!(
        "func() [][]{} {{ m := {value}; rows := make([][]{}, m.Rows); for i := range rows {{ start := i * m.Cols; rows[i] = m.Data[start : start + m.Cols] }}; return rows }}()",
        element_go, element_go,
    );
    Ok(format!(
        "{list}({rows}, func(row []{element_go}) string {{ return {list}(row, func(item {element_go}) string {{ return {element_show} }}) }})"
    ))
}

/// The list shell both a `list` and a tensor's flat data print through: each
/// element shown as a composite member (text quoted, chars as `'q'`).
fn list_member(codegen: &GoCodegen<'_>, value: &str, elem: TypeId) -> Result<String, CodegenError> {
    let elem_go = type_to_go(codegen, elem)?;
    let item = show_member(codegen, "item", elem, false)?;
    let list = codegen.rt_helper(&DISPLAY_LIST)?;
    Ok(format!(
        "{list}({value}, func(item {elem_go}) string {{ return {item} }})"
    ))
}

/// `rt.MapDisplay(<map>, <key renderer>, <value renderer>)`: a `tabula` as
/// `{"k": v, ...}`, each key and value shown as a composite member (text
/// quoted, decimals as `1.25`). The `{..}` shell lives in the faber/rt module;
/// the type-aware renderers stay at the call site as closures.
pub(crate) fn map_display(
    codegen: &GoCodegen<'_>,
    value: &str,
    key_ty: TypeId,
    value_ty: TypeId,
) -> Result<String, CodegenError> {
    let key_go = crate::types::map_key_type_to_go(codegen, key_ty)?;
    let value_go = type_to_go(codegen, value_ty)?;
    let key_show = show_member(codegen, "key", key_ty, false)?;
    let value_show = show_member(codegen, "item", value_ty, false)?;
    // `rt.MapDisplay` is not in the canonical helper table yet; record the
    // display namespace so the file imports `faber/rt`.
    codegen
        .runtime_refs
        .note(radix_codegen_shared::runtime_api::Namespace::Display);
    Ok(format!(
        "rt.MapDisplay({value}, func(key {key_go}) string {{ return {key_show} }}, func(item {value_go}) string {{ return {value_show} }})"
    ))
}

/// `rt.SetDisplay(<set>, <element renderer>)`: a `copia` in list shape
/// `[a, b]`, each element shown as a list member (text quoted, decimals as
/// `1.25`). The order is the map's iteration order; the language leaves a
/// set's order unspecified and a print does not sort.
pub(crate) fn set_display(
    codegen: &GoCodegen<'_>,
    value: &str,
    elem_ty: TypeId,
) -> Result<String, CodegenError> {
    let elem_go = crate::types::map_key_type_to_go(codegen, elem_ty)?;
    let elem_show = show_member(codegen, "item", elem_ty, false)?;
    codegen
        .runtime_refs
        .note(radix_codegen_shared::runtime_api::Namespace::Display);
    // An optional element is keyed by value (`struct{ V T; Ok bool }`); the
    // printer reads it back as its `*T` first.
    if super::optional_key_inner(codegen, elem_ty).is_some() {
        let ptr_go = crate::types::type_to_go(codegen, elem_ty)?;
        let unwrap = super::optional_key_unwrap_func(&elem_go, &ptr_go);
        return Ok(format!(
            "rt.SetDisplay({value}, func(key {elem_go}) string {{ item := {unwrap}(key); return {elem_show} }})"
        ));
    }
    Ok(format!(
        "rt.SetDisplay({value}, func(item {elem_go}) string {{ return {elem_show} }})"
    ))
}

/// The Go type a tuple part is boxed at and asserted back to, or `None` when
/// the part rides `any` unchanged. A tuple value is the `[]any` carrier, so a
/// nested tuple part asserts to `[]any` (its own `type_to_go` spelling is
/// `any`).
pub(crate) fn tuple_part_go_type(
    codegen: &GoCodegen<'_>,
    part: TypeId,
) -> Result<Option<String>, CodegenError> {
    if matches!(
        normalize_receiver_type(codegen.types.get(part), codegen.types),
        Type::Tuple(_)
    ) {
        return Ok(Some("[]any".to_owned()));
    }
    let go_ty = type_to_go(codegen, part)?;
    Ok((go_ty != "any").then_some(go_ty))
}

/// A Go expression reading part `index` of the tuple carrier `base` at the
/// part's declared Go type.
pub(crate) fn tuple_part_read(
    codegen: &GoCodegen<'_>,
    base: &str,
    index: usize,
    part: TypeId,
) -> Result<String, CodegenError> {
    Ok(match tuple_part_go_type(codegen, part)? {
        Some(go_ty) => format!("{base}[{index}].({go_ty})"),
        None => format!("{base}[{index}]"),
    })
}

/// `iuncta [a, b]`: a tuple as Latin, locale-independent text with each part
/// shown as a composite member at its declared type (text quoted, decimals as
/// `1.25`). The carrier is `[]any`, so the closure takes `any` and reads every
/// part back at its declared Go type.
pub(crate) fn tuple_display(
    codegen: &GoCodegen<'_>,
    value: &str,
    parts: &[TypeId],
) -> Result<String, CodegenError> {
    if parts.is_empty() {
        return Ok(format!(
            "func(any) string {{ return \"{} []\" }}({value})",
            codegen.display_tokens().tuple
        ));
    }
    let mut shown: Vec<String> = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let read = tuple_part_read(codegen, "t", index, *part)?;
        shown.push(show_member(codegen, &read, *part, false)?);
    }
    Ok(format!(
        "func(v any) string {{ t := v.([]any); return \"{} [\" + {} + \"]\" }}({value})",
        codegen.display_tokens().tuple,
        shown.join(" + \", \" + ")
    ))
}

/// The present member of an option held in Go variable `var`: an option of a
/// genus is the `*T` itself and its print helper takes `*T`, so the pointer is
/// shown as is; every other option is `*T` over a value and is dereferenced.
pub(crate) fn option_payload(codegen: &GoCodegen<'_>, var: &str, inner: TypeId) -> String {
    if crate::types::is_genus_pointer(codegen, inner) && show_def_of_type(codegen, inner).is_some()
    {
        var.to_owned()
    } else {
        format!("(*{var})")
    }
}

fn show_option(
    codegen: &GoCodegen<'_>,
    value: &str,
    inner: TypeId,
) -> Result<String, CodegenError> {
    let shown = show_member(
        codegen,
        option_payload(codegen, "o", inner).as_str(),
        inner,
        false,
    )?;
    Ok(format!(
        "func() string {{ o := {value}; if o == nil {{ return {} }}; return {shown} }}()",
        codegen.none_literal()
    ))
}

/// One field of a payload: its Go field name, type, and `sponte` flag.
struct ShowField {
    name: String,
    go_name: String,
    ty: TypeId,
    sponte: bool,
}

/// `"Head { a = " + <a> + ", b = " + <b> + " }"`; with no fields a genus is
/// `"Head {}"` and a variant (`variant`) the bare `"Head"`.
fn literal_expr(
    codegen: &GoCodegen<'_>,
    head: &str,
    receiver: &str,
    fields: &[ShowField],
    variant: bool,
) -> Result<String, CodegenError> {
    if fields.is_empty() {
        let text = if variant {
            head.to_owned()
        } else {
            format!("{head} {{}}")
        };
        return Ok(format!("{text:?}"));
    }
    let mut parts: Vec<String> = Vec::with_capacity(fields.len() * 2 + 1);
    for (index, field) in fields.iter().enumerate() {
        let lead = if index == 0 {
            format!("{head} {{ {} = ", field.name)
        } else {
            format!(", {} = ", field.name)
        };
        parts.push(format!("{lead:?}"));
        let value = format!("{receiver}.{}", field.go_name);
        parts.push(show_member(codegen, &value, field.ty, field.sponte)?);
    }
    parts.push("\" }\"".to_owned());
    Ok(parts.join(" + "))
}

fn struct_helper(
    codegen: &GoCodegen<'_>,
    type_name: &str,
    source_name: &str,
    type_params: &[radix_hir::HirTypeParam],
    fields: &[ShowField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let body = literal_expr(codegen, source_name, "v", fields, false)?;
    // A generic genus shows through a generic helper over `*Box[T]`.
    let names: Vec<&str> = radix_hir::HirTypeParam::typus_params(type_params)
        .map(|param| codegen.resolve_def(param.def_id))
        .collect();
    let (decl, applied) = if names.is_empty() {
        (String::new(), String::new())
    } else {
        let decl: Vec<String> = names.iter().map(|name| format!("{name} any")).collect();
        (
            format!("[{}]", decl.join(", ")),
            format!("[{}]", names.join(", ")),
        )
    };
    writer.writeln(&format!(
        "func faberShow{type_name}{decl}(v *{type_name}{applied}) string {{"
    ));
    writer.writeln(&format!("    return {body}"));
    writer.writeln("}");
    Ok(())
}

fn enum_helper(
    codegen: &GoCodegen<'_>,
    type_name: &str,
    source_name: &str,
    commune: &[ShowField],
    variants: &[(String, String, Vec<ShowField>)],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln(&format!(
        "func faberShow{type_name}(v {type_name}) string {{"
    ));
    let binds = !commune.is_empty() || variants.iter().any(|(_, _, fields)| !fields.is_empty());
    if binds {
        writer.writeln("    switch x := v.(type) {");
    } else {
        writer.writeln("    switch v.(type) {");
    }
    for (go_variant, source_variant, fields) in variants {
        let all: Vec<ShowField> = commune
            .iter()
            .chain(fields.iter())
            .map(|field| ShowField {
                name: field.name.clone(),
                go_name: field.go_name.clone(),
                ty: field.ty,
                sponte: field.sponte,
            })
            .collect();
        let head = format!("{source_name}.{source_variant}");
        let body = literal_expr(codegen, &head, "x", &all, true)?;
        writer.writeln(&format!("    case {go_variant}:"));
        writer.writeln(&format!("        return {body}"));
    }
    writer.writeln("    }");
    writer.writeln("    return fmt.Sprint(v)");
    writer.writeln("}");
    Ok(())
}

/// Emit the print helpers for the given definitions, in declaration order.
///
/// # Errors
///
/// Returns `CodegenError` when a field type has no Go spelling.
pub fn render_show_helpers(
    codegen: &GoCodegen<'_>,
    hir: &HirModule,
    defs: &handroll::FxHashSet<DefId>,
) -> Result<String, CodegenError> {
    let mut writer = CodeWriter::new();
    for item in &hir.items {
        if !defs.contains(&item.def_id) {
            continue;
        }
        let Some(type_name) = codegen.show_type_name(item.def_id) else {
            continue;
        };
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                let fields: Vec<ShowField> = strukt
                    .fields
                    .iter()
                    .filter(|field| !field.is_static())
                    .map(|field| {
                        let name = codegen.resolve_symbol(field.name);
                        ShowField {
                            name: name.to_owned(),
                            go_name: capitalize(name),
                            ty: field.ty,
                            sponte: field.sponte,
                        }
                    })
                    .collect();
                struct_helper(
                    codegen,
                    type_name,
                    codegen.resolve_symbol(strukt.name),
                    &strukt.type_params,
                    &fields,
                    &mut writer,
                )?;
            }
            HirItemKind::Enum(enum_item) => {
                let payload = |name: radix_lexer::Symbol, ty: TypeId| {
                    let name = codegen.resolve_symbol(name);
                    ShowField {
                        name: name.to_owned(),
                        go_name: capitalize(name),
                        ty,
                        sponte: false,
                    }
                };
                let commune: Vec<ShowField> = enum_item
                    .commune_fields
                    .iter()
                    .map(|field| payload(field.name, field.ty))
                    .collect();
                let variants: Vec<(String, String, Vec<ShowField>)> = enum_item
                    .variants
                    .iter()
                    .map(|variant| {
                        let source = codegen.resolve_symbol(variant.name);
                        (
                            codegen.variant_type_name(variant.def_id, variant.name),
                            source.to_owned(),
                            variant
                                .fields
                                .iter()
                                .map(|field| payload(field.name, field.ty))
                                .collect(),
                        )
                    })
                    .collect();
                enum_helper(
                    codegen,
                    type_name,
                    codegen.resolve_symbol(enum_item.name),
                    &commune,
                    &variants,
                    &mut writer,
                )?;
            }
            _ => continue,
        }
        writer.newline();
    }
    Ok(writer.finish())
}
