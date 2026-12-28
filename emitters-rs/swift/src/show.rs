//! Swift `print` shapes for `genus` and `discretio` values (D2.8).
//!
//! `print` of a `genus` shows its construction literal, `Pulsus { x = 1, y =
//! "hello" }`: the type name, the fields in declaration order, `=` for a value,
//! text fields quoted, nested genus values by the same rule. A `discretio`
//! variant prints qualified, `Node.Variant { x = 1 }`; a variant with no fields
//! prints `Node.Variant` without braces, as does every member of an all-unit
//! `discretio` or an `ordo`. A genus with no fields prints `Pulsus {}`.
//!
//! Swift's `print` renders a class as `prog.Pulsus` and an enum case as
//! `Click(x: 3, y: "z")`, so every genus and discretio gets a
//! `CustomStringConvertible` extension declaring `description`; `print`,
//! string interpolation, and the elements of a printed `list` all read it. A
//! type that already declares a `description` member keeps its own.

use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirEnum, HirStruct};
use radix_lexer::Symbol;
use radix_types::{Primitive, Type, TypeId};

/// One payload field: its Swift name and type, and whether it is `sponte`.
struct ShowField {
    name: String,
    ty: TypeId,
    sponte: bool,
}

/// Strip aliases and references down to the type a display renders.
fn shown_type<'a>(codegen: &'a SwiftCodegen<'_>, mut ty: TypeId) -> &'a Type {
    loop {
        match codegen.ty(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            other => return other,
        }
    }
}

/// Whether a member of type `ty` inside a composite needs an explicit show
/// expression: Swift's own element description already prints quoted text and
/// nominal values, but prints booleans as `true`, options as `Optional(3)` and
/// chars and ascii as scalars or byte arrays.
pub(crate) fn needs_member_show(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    if crate::expr::optional_payload(codegen, ty).is_some() {
        return true;
    }
    match shown_type(codegen, ty) {
        Type::Primitive(
            Primitive::Bool | Primitive::Ascii | Primitive::Float | Primitive::None | Primitive::Json,
        )
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Option(_)
        // Swift prints the carrier in decimal; a bits value shows as hex.
        | Type::Bits(_)
        // Swift prints `nan` and exponent forms; Faber prints `NaN` and plain digits.
        | Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(..)
        // Swift prints a dictionary as `["k": v]`; Faber shows `{"k": v}`.
        | Type::Map(..)
        // Every tuple prints under its `iuncta` head, whatever its elements.
        | Type::Tuple(_)
        // Ranges and cursors have Swift tuple/class debug descriptions.
        | Type::Range(..)
        | Type::Cursor(_)
        // A type parameter is only known at run time.
        | Type::Param(_)
        // A matrix has its own value carrier and needs row-major rendering.
        | Type::Matrix(..)
        // A tensor is a reference carrier, not a Swift collection description.
        | Type::Tensor(..) => true,
        Type::SizedNumeric(Primitive::Int, width) => width.is_decimal(),
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::Stack(elem)
        | Type::BoundedStack { element: elem, .. }
        | Type::Vector(elem, _)
        | Type::Set(elem) => needs_member_show(codegen, *elem),
        Type::Record(fields) => crate::types::record_has_description_field(codegen, fields),
        _ => false,
    }
}

/// A Swift `String` expression showing `value` of type `ty` as a member of a
/// composite (a genus or variant literal, a `list`, or a `tabula`): text is quoted as in
/// source, a char prints as `'q'`, an absent option is `nihil` and a present
/// one its bare member.
pub(crate) fn show_member(
    codegen: &SwiftCodegen<'_>,
    value: &str,
    ty: TypeId,
    sponte: bool,
) -> String {
    if sponte {
        return show_option(codegen, value, ty);
    }
    if let Some(inner) = crate::expr::optional_payload(codegen, ty) {
        return show_option(codegen, value, inner);
    }
    match shown_type(codegen, ty) {
        Type::Option(inner) => show_option(codegen, value, *inner),
        Type::Cursor(elem) => {
            let item = show_member(codegen, "$0", *elem, false);
            format!("(\"[\" + Array({value}).map {{ {item} }}.joined(separator: \", \") + \"]\")")
        }
        Type::Range(..) => crate::expr::control::format_intervallum_display(codegen, ty, value)
            .unwrap_or_else(|_| format!("String(describing: {value})")),
        Type::Primitive(Primitive::Json) => format!("faberJSONShow({value})"),
        // Tensor's Sequence walks its flat row-major storage without copying
        // the elements into a separate list before formatting them.
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::Stack(elem)
        | Type::BoundedStack { element: elem, .. }
        | Type::Vector(elem, _)
        | Type::Tensor(elem, _) => {
            let item = show_member(codegen, "$0", *elem, false);
            format!("(\"[\" + {value}.map {{ {item} }}.joined(separator: \", \") + \"]\")")
        }
        Type::BoundedBytes { .. } => {
            codegen.uses_bits_helper.set(true);
            format!(
                "(\"[\" + {value}.map {{ faberBitsHex($0) }}.joined(separator: \", \") + \"]\")"
            )
        }
        Type::Matrix(element, _) => {
            let row = "_fabmatrix.data[_fabrow * _fabmatrix.cols + _fabcol]";
            let item = show_member(codegen, row, *element, false);
            let element_ty =
                crate::types::type_to_swift(codegen, *element).unwrap_or_else(|_| "_".to_owned());
            // The payload is an explicit argument so a surrounding `.map { … $0 … }`
            // keeps `$0` in the outer closure. An inner `let _fabmatrix = $0`
            // would bind the shorthand to this closure, which is then called
            // with no argument.
            format!(
                "({{ (_fabmatrix: FaberMatrix<{element_ty}>) -> String in var _fabrows: [String] = []; for _fabrow in 0..<_fabmatrix.rows {{ var _fabitems: [String] = []; for _fabcol in 0..<_fabmatrix.cols {{ _fabitems.append({item}) }}; _fabrows.append(\"[\" + _fabitems.joined(separator: \", \") + \"]\") }}; return \"[\" + _fabrows.joined(separator: \", \") + \"]\" }})({value})"
            )
        }
        // A `copia` prints in list shape, its elements shown as a `list`
        // shows them; the array is built in the set's own order (no sort).
        Type::Set(elem) => {
            let item = show_member(codegen, "$0", *elem, false);
            format!("(\"[\" + Array({value}).map {{ {item} }}.joined(separator: \", \") + \"]\")")
        }
        // Entry order is unspecified (a Swift `Dictionary` has none).
        Type::Map(key, entry) => {
            let key = show_member(codegen, "$0.key", *key, false);
            let entry = show_member(codegen, "$0.value", *entry, false);
            format!(
                "(\"{{\" + {value}.map {{ {key} + \": \" + {entry} }}.joined(separator: \", \") + \"}}\")"
            )
        }
        // `iuncta [a, b]` with each element shown as a composite member. The
        // elements are read by position off `value`, which must be a path that
        // is cheap and safe to repeat (a binding or `$0`), never an effect.
        Type::Tuple(elements) => {
            let parts: Vec<String> = elements
                .iter()
                .enumerate()
                .map(|(index, element)| {
                    let position = if elements.len() == 1 {
                        value.to_owned()
                    } else {
                        format!("{value}.{index}")
                    };
                    let shown = show_member(codegen, &position, *element, false);
                    format!("\\({shown})")
                })
                .collect();
            format!(
                "\"{} [{}]\"",
                codegen.display_tokens().tuple,
                parts.join(", ")
            )
        }
        // A generic member's type is unknown here, so the member is shown by
        // its dynamic type: text quoted, a bool as the locale's token.
        Type::Param(_) => {
            let tokens = codegen.display_tokens();
            let describable_arm = if codegen.has_description_field_record() {
                format!(
                    "if let d = v as? __FaberRecordDescribable {{ return d.{}() }}; ",
                    codegen.record_describable_method()
                )
            } else {
                String::new()
            };
            format!(
                "({{ (v: Any) -> String in {describable_arm}if let s = v as? String {{ return String(reflecting: s) }}; if let b = v as? Bool {{ return b ? \"{}\" : \"{}\" }}; return String(describing: v) }})({value})",
                tokens.true_, tokens.false_
            )
        }
        Type::Primitive(Primitive::String) => format!("String(reflecting: {value})"),
        Type::BoundedString { .. } => format!("String(reflecting: {value}.text)"),
        // Every `ascii` / `ascii<N>` (D10.5: `ascii<1>` is text, not the char
        // type) prints double-quoted; only a `littera` is a char.
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
            format!("String(reflecting: String(decoding: {value}, as: UTF8.self))")
        }
        Type::Primitive(Primitive::Bool) => {
            let tokens = codegen.display_tokens();
            format!("({value} ? \"{}\" : \"{}\")", tokens.true_, tokens.false_)
        }
        Type::Primitive(Primitive::None) => format!("\"{}\"", codegen.display_tokens().none),
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            format!("faberDecFmt(faberDecOf({value}))")
        }
        Type::Bits(_) => crate::bits::show_bits(codegen, value, ty)
            .unwrap_or_else(|| format!("String(describing: {value})")),
        Type::Record(fields) if crate::types::record_has_description_field(codegen, fields) => {
            format!("{value}.{}()", codegen.record_describable_method())
        }
        _ => crate::float_display::show_float(codegen, value, ty)
            .unwrap_or_else(|| format!("String(describing: {value})")),
    }
}

fn show_option(codegen: &SwiftCodegen<'_>, value: &str, inner: TypeId) -> String {
    let shown = show_member(codegen, "$0", inner, false);
    format!(
        "({value}.map {{ {shown} }} ?? \"{}\")",
        codegen.display_tokens().none
    )
}

/// `"Head { a = " + <a> + ", b = " + <b> + " }"`; with no fields a genus is
/// `"Head {}"` and a variant (`variant`) the bare `"Head"`.
fn literal_expr(
    codegen: &SwiftCodegen<'_>,
    head: &str,
    fields: &[(ShowField, String)],
    variant: bool,
) -> String {
    if fields.is_empty() {
        let text = if variant {
            head.to_owned()
        } else {
            format!("{head} {{}}")
        };
        return format!("{text:?}");
    }
    // One interpolated literal: a chain of `+` over many operands defeats
    // Swift's expression type checker on wide types.
    let segments: Vec<String> = fields
        .iter()
        .enumerate()
        .map(|(index, (field, value))| {
            let shown = show_member(codegen, value, field.ty, field.sponte);
            if index == 0 {
                format!("{head} {{ {} = \\({shown})", field.name)
            } else {
                format!(", {} = \\({shown})", field.name)
            }
        })
        .collect();
    format!("\"{} }}\"", segments.concat())
}

fn field_named(codegen: &SwiftCodegen<'_>, name: Symbol, ty: TypeId, sponte: bool) -> ShowField {
    ShowField {
        name: codegen.resolve_symbol(name).to_owned(),
        ty,
        sponte,
    }
}

fn access(codegen: &SwiftCodegen<'_>) -> &'static str {
    if codegen.is_library_mode() {
        "public "
    } else {
        ""
    }
}

/// Whether a genus gets a synthesized `description` (it does unless it
/// already declares a member of that name).
pub(crate) fn genus_shows(codegen: &SwiftCodegen<'_>, strukt: &HirStruct) -> bool {
    !strukt
        .fields
        .iter()
        .any(|field| codegen.resolve_symbol(field.name) == "description")
        && !strukt
            .methods
            .iter()
            .any(|method| codegen.resolve_symbol(method.func.name) == "description")
}

/// Whether a discretio gets a synthesized `description`.
pub(crate) fn discretio_shows(codegen: &SwiftCodegen<'_>, enum_item: &HirEnum) -> bool {
    !enum_item
        .commune_fields
        .iter()
        .any(|field| codegen.resolve_symbol(field.name) == "description")
}

/// The display text for one payload in a synthesized value-union carrier.
pub(crate) fn union_payload_description(
    codegen: &SwiftCodegen<'_>,
    value: &str,
    ty: TypeId,
) -> String {
    match shown_type(codegen, ty) {
        Type::Primitive(Primitive::String) => value.to_owned(),
        Type::BoundedString { .. } => format!("{value}.text"),
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
            format!("String(decoding: {value}, as: UTF8.self)")
        }
        Type::Primitive(Primitive::Bool) => {
            let tokens = codegen.display_tokens();
            format!("({value} ? {:?} : {:?})", tokens.true_, tokens.false_)
        }
        Type::Primitive(Primitive::None) => format!("{:?}", codegen.display_tokens().none),
        _ => show_member(codegen, value, ty, false),
    }
}

/// Emit the `CustomStringConvertible` extension (or collision-safe helper
/// method when `description` is a stored field) of a structural record carrier.
pub(crate) fn write_record_description(
    codegen: &SwiftCodegen<'_>,
    name: &str,
    fields: &handroll::FxHashMap<Symbol, TypeId>,
    order_field: &str,
    writer: &mut CodeWriter,
) {
    let has_description_field = crate::types::record_has_description_field(codegen, fields);
    let desc_method = codegen.record_describable_method();
    let name = codegen.file_scope_type_name(name);
    let mut extension = CodeWriter::new();
    if has_description_field {
        extension.writeln(&format!("extension {name}: __FaberRecordDescribable {{"));
    } else {
        extension.writeln(&format!("extension {name}: CustomStringConvertible {{"));
    }
    let header = if has_description_field {
        format!("{}func {desc_method}() -> String {{", access(codegen))
    } else {
        format!("{}var description: String {{", access(codegen))
    };
    extension.indented(|writer| {
        if fields.is_empty() {
            writer.writeln(&header);
            writer.indented(|writer| writer.writeln("return \"{}\""));
            writer.writeln("}");
            return;
        }
        writer.writeln(&header);
        writer.indented(|writer| {
            writer.writeln("var parts: [String] = []");
            writer.writeln(&format!("for label in self.{order_field} {{"));
            writer.indented(|writer| {
                writer.writeln("switch label {");
                let mut ordered = fields.iter().collect::<Vec<_>>();
                ordered.sort_by_key(|(field, _)| codegen.resolve_symbol(**field));
                for (field, field_ty) in ordered {
                    let label = codegen.resolve_symbol(*field);
                    let escaped_label = crate::expr::literal::escape_swift_string(label);
                    let inner_label = &escaped_label[1..escaped_label.len() - 1];
                    let value = format!("self.{}", codegen.resolve_ident(*field));
                    let shown = show_member(codegen, &value, *field_ty, false);
                    writer.writeln(&format!(
                        "case {escaped_label}: parts.append(\"{inner_label} = \\({shown})\")"
                    ));
                }
                writer.writeln("default: break");
                writer.writeln("}");
            });
            writer.writeln("}");
            writer.writeln("return \"{ \" + parts.joined(separator: \", \") + \" }\"");
        });
        writer.writeln("}");
    });
    extension.writeln("}");
    codegen.emit_extension(writer, &extension.finish());
}

/// The `description` member of a genus that shows structurally.
pub(crate) fn genus_description_member(codegen: &SwiftCodegen<'_>, strukt: &HirStruct) -> String {
    let name = codegen.resolve_symbol(strukt.name);
    let fields: Vec<(ShowField, String)> = strukt
        .fields
        .iter()
        .filter(|field| !field.is_static())
        .map(|field| {
            let shown = field_named(codegen, field.name, field.ty, field.sponte);
            let value = format!("self.{}", codegen.resolve_ident(field.name));
            (shown, value)
        })
        .collect();
    let body = literal_expr(codegen, name, &fields, false);
    format!(
        "{}var description: String {{ return {body} }}",
        access(codegen)
    )
}

/// Emit the `CustomStringConvertible` extension of a genus after its class.
pub(crate) fn write_genus_description(
    codegen: &SwiftCodegen<'_>,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) {
    if !genus_shows(codegen, strukt) {
        return;
    }
    let member = genus_description_member(codegen, strukt);
    let shown_name = codegen.file_scope_type_name(&codegen.resolve_ident(strukt.name));
    let mut extension = CodeWriter::new();
    extension.newline();
    extension.writeln(&format!(
        "extension {shown_name}: CustomStringConvertible {{"
    ));
    extension.writeln(&format!("    {member}"));
    extension.writeln("}");
    codegen.emit_extension(writer, &extension.finish());
}

/// Emit the `CustomStringConvertible` extension of a discretio after its enum.
pub(crate) fn write_discretio_description(
    codegen: &SwiftCodegen<'_>,
    enum_item: &HirEnum,
    writer: &mut CodeWriter,
) {
    if !discretio_shows(codegen, enum_item) {
        return;
    }
    let enum_name = codegen.resolve_symbol(enum_item.name);
    let shown_name = codegen.file_scope_type_name(&codegen.resolve_ident(enum_item.name));
    let mut extension = CodeWriter::new();
    extension.newline();
    extension.writeln(&format!(
        "extension {shown_name}: CustomStringConvertible {{"
    ));
    extension.indented(|writer| {
        writer.writeln(&format!("{}var description: String {{", access(codegen)));
        writer.indented(|writer| {
            writer.writeln("switch self {");
            for variant in &enum_item.variants {
                let variant_name = codegen.resolve_symbol(variant.name);
                let fields: Vec<(ShowField, String)> = enum_item
                    .commune_fields
                    .iter()
                    .map(|field| (field.name, field.ty))
                    .chain(variant.fields.iter().map(|field| (field.name, field.ty)))
                    .enumerate()
                    .map(|(index, (name, ty))| {
                        (field_named(codegen, name, ty, false), format!("f{index}"))
                    })
                    .collect();
                let head = format!("{enum_name}.{variant_name}");
                let variant_ident = codegen.resolve_ident(variant.name);
                let body = literal_expr(codegen, &head, &fields, true);
                if fields.is_empty() {
                    writer.writeln(&format!("case .{variant_ident}: return {body}"));
                } else {
                    let binds: Vec<String> = fields
                        .iter()
                        .map(|(_, value)| format!("let {value}"))
                        .collect();
                    writer.writeln(&format!(
                        "case .{variant_ident}({}): return {body}",
                        binds.join(", ")
                    ));
                }
            }
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    extension.writeln("}");
    codegen.emit_extension(writer, &extension.finish());
}
