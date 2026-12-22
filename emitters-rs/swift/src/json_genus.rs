//! `genus` to `json` and `json` to `genus` conversions.
//!
//! A genus encodes to the ordered `FaberJSON` carrier, one member per instance
//! field in declaration order, under its `@ json { name = ... }` wire key (the
//! first field of the first `json` annotation) or its declared name. A `json`
//! object decodes by the same keys: a missing required key, a wrong-typed
//! member or a non-object root is the conversion fault `valor to genus
//! conversion failed`, or the authored `⊥` recovery.
//!
//! Per-genus encode and decode functions are emitted once, after the body, for
//! each genus a conversion names; wire keys reach them only as escaped string
//! literals. A genus holding a field this lowering cannot carry (a sized
//! number, a map, a field default) is refused by name, never cast.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirExpression, HirItemKind, HirModule};
use radix_types::{Primitive, Type, TypeId};

use crate::expr::generate_expr;
use crate::expr::literal::escape_swift_string;

/// One instance field of a genus, as the wire sees it.
pub(crate) struct JsonField {
    /// The Swift member and initializer label.
    ident: String,
    /// The JSON object key.
    key: String,
    ty: TypeId,
    /// A `sponte` field: the slot is optional.
    sponte: bool,
    /// The field declares a default value.
    has_default: bool,
}

/// A genus' wire shape: its Swift type name and its instance fields.
pub(crate) struct JsonGenusShape {
    type_name: String,
    fields: Vec<JsonField>,
    generic: bool,
}

/// The wire shapes of every genus declared in `hir`.
pub(crate) fn collect_shapes(
    codegen: &SwiftCodegen<'_>,
    hir: &HirModule,
) -> handroll::FxHashMap<DefId, JsonGenusShape> {
    let mut shapes = handroll::FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let fields = strukt
            .fields
            .iter()
            .filter(|field| !field.is_static())
            .map(|field| JsonField {
                ident: codegen.resolve_ident(field.name).into_owned(),
                key: wire_key(codegen, field)
                    .unwrap_or_else(|| codegen.resolve_symbol(field.name).to_owned()),
                ty: field.ty,
                sponte: field.sponte,
                has_default: field.init.is_some(),
            })
            .collect();
        shapes.insert(
            item.def_id,
            JsonGenusShape {
                type_name: codegen.resolve_def(item.def_id).replace('`', ""),
                fields,
                generic: !strukt.type_params.is_empty(),
            },
        );
    }
    shapes
}

/// The wire key an `@ json` annotation gives a field: the string in the first
/// field of the first `json` annotation, else none (the declared name).
fn wire_key(codegen: &SwiftCodegen<'_>, field: &radix_hir::HirField) -> Option<String> {
    let annotation = field
        .annotations
        .iter()
        .find(|annotation| codegen.resolve_symbol(annotation.family) == "json")?;
    let first = annotation.fields.first()?;
    match &first.value {
        radix_hir::HirAnnotationValue::String(symbol) => {
            Some(codegen.resolve_symbol(*symbol).to_owned())
        }
        radix_hir::HirAnnotationValue::Expr(expr) => match &expr.kind {
            radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::String(symbol)) => {
                Some(codegen.resolve_symbol(*symbol).to_owned())
            }
            _ => None,
        },
        _ => None,
    }
}

/// The wire form of one field type.
#[derive(Clone)]
enum Kind {
    Int,
    Double,
    Bool,
    Text,
    Genus(DefId),
    List(Box<Kind>),
    Option(Box<Kind>),
}

fn kind_of(codegen: &SwiftCodegen<'_>, ty: TypeId, visiting: &mut Vec<DefId>) -> Option<Kind> {
    match codegen.ty(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => kind_of(codegen, *inner, visiting),
        Type::Primitive(Primitive::Int) => Some(Kind::Int),
        Type::Primitive(Primitive::Float) => Some(Kind::Double),
        Type::Primitive(Primitive::Bool) => Some(Kind::Bool),
        Type::Primitive(Primitive::String) => Some(Kind::Text),
        Type::Struct(def_id) => {
            genus_supported(codegen, *def_id, visiting).then_some(Kind::Genus(*def_id))
        }
        Type::Array(elem) => Some(Kind::List(Box::new(kind_of(codegen, *elem, visiting)?))),
        Type::Option(inner) => Some(Kind::Option(Box::new(kind_of(codegen, *inner, visiting)?))),
        _ => None,
    }
}

/// Whether every field of the genus has a wire form here. A genus already
/// being examined counts as supported, so a self-referential genus resolves.
fn genus_supported(codegen: &SwiftCodegen<'_>, def_id: DefId, visiting: &mut Vec<DefId>) -> bool {
    if visiting.contains(&def_id) {
        return true;
    }
    let Some(shape) = codegen.json_genus_shape(def_id) else {
        return false;
    };
    if shape.generic {
        return false;
    }
    visiting.push(def_id);
    let supported = shape
        .fields
        .iter()
        .all(|field| !field.has_default && kind_of(codegen, field.ty, visiting).is_some());
    visiting.pop();
    supported
}

/// A valid feature this crate has not implemented yet.
fn not_yet(type_name: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "Swift cannot convert genus `{type_name}` to or from json: a field has no json wire form on this target"
        ),
        vec![
            DiagnosticArg::new("issue", "swift_json_genus_unsupported"),
            DiagnosticArg::new("type", type_name.to_owned()),
        ],
    )
}

/// The genus a conversion operand names, looking through aliases and access
/// markers.
fn genus_of(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<DefId> {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Struct(def_id) => return Some(*def_id),
            _ => return None,
        }
    }
}

fn is_json(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Json) => return true,
            _ => return false,
        }
    }
}

fn helper_suffix(shape: &JsonGenusShape) -> String {
    shape
        .type_name
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Emit `source ↦ json` (genus source) or `source ↦ Genus` (json source).
/// Returns false when the pair is neither, leaving the caller's route to run.
pub(crate) fn try_generate_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    if is_json(codegen, target_ty)
        && let Some(def_id) = genus_of(codegen, source_ty)
    {
        let shape = request(codegen, def_id)?;
        writer.write(&format!(
            "FaberJSON(members: faberJSONMembers_{}(",
            helper_suffix(shape)
        ));
        generate_expr(codegen, source, writer)?;
        writer.write("))");
        return Ok(true);
    }
    if is_json(codegen, source_ty)
        && let Some(def_id) = genus_of(codegen, target_ty)
    {
        let shape = request(codegen, def_id)?;
        writer.write(&format!(
            "({{ guard let _fabgenus = faberJSONDecode_{}(.object((",
            helper_suffix(shape)
        ));
        generate_expr(codegen, source, writer)?;
        writer.write(").members)) else { ");
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr(codegen, rec, writer)?;
        } else {
            codegen.uses_trap_helpers.set(true);
            writer.write("faberFail(\"value to record conversion failed\", 65)");
        }
        writer.write(" }; return _fabgenus })()");
        return Ok(true);
    }
    Ok(false)
}

/// Queue a genus (and, as its helpers are written, its nested genus) for
/// helper emission, refusing one with an unsupported field.
fn request<'c>(
    codegen: &'c SwiftCodegen<'_>,
    def_id: DefId,
) -> Result<&'c JsonGenusShape, CodegenError> {
    let Some(shape) = codegen.json_genus_shape(def_id) else {
        return Err(not_yet("?"));
    };
    if !genus_supported(codegen, def_id, &mut Vec::new()) {
        return Err(not_yet(&shape.type_name));
    }
    let mut requested = codegen.json_genus_requested.borrow_mut();
    if !requested.contains(&def_id) {
        requested.push(def_id);
    }
    Ok(shape)
}

fn encode_expr(codegen: &SwiftCodegen<'_>, kind: &Kind, value: &str) -> String {
    match kind {
        Kind::Int => format!(".number(String({value}))"),
        Kind::Double => {
            codegen.uses_float_display.set(true);
            format!(".number(faberFractus64({value}))")
        }
        Kind::Bool => format!(".bool({value})"),
        Kind::Text => format!(".string({value})"),
        Kind::Genus(def_id) => {
            let suffix = codegen
                .json_genus_shape(*def_id)
                .map(helper_suffix)
                .unwrap_or_default();
            format!(".object(faberJSONMembers_{suffix}({value}))")
        }
        Kind::List(elem) => {
            format!(
                ".array({value}.map {{ {} }})",
                encode_expr(codegen, elem, "$0")
            )
        }
        Kind::Option(inner) => {
            format!(
                "({value}.map {{ {} }} ?? .null)",
                encode_expr(codegen, inner, "$0")
            )
        }
    }
}

/// An optional-valued Swift expression decoding the `FaberJSONValue` `value`.
/// An option kind decodes to a doubly optional result so a JSON null is not
/// confused with a failure.
fn decode_expr(codegen: &SwiftCodegen<'_>, kind: &Kind, value: &str) -> String {
    match kind {
        Kind::Int => format!("faberJSONInt({value})"),
        Kind::Double => format!("faberJSONDouble({value})"),
        Kind::Bool => format!("faberJSONBool({value})"),
        Kind::Text => format!("faberJSONText({value})"),
        Kind::Genus(def_id) => {
            let suffix = codegen
                .json_genus_shape(*def_id)
                .map(helper_suffix)
                .unwrap_or_default();
            format!("faberJSONDecode_{suffix}({value})")
        }
        Kind::List(elem) => format!(
            "faberJSONList({value}) {{ {} }}",
            decode_expr(codegen, elem, "$0")
        ),
        Kind::Option(inner) => format!(
            "faberJSONOption({value}) {{ {} }}",
            decode_expr(codegen, inner, "$0")
        ),
    }
}

const SUPPORT: &str = r#"private func faberJSONInt(_ v: FaberJSONValue) -> Int? { if case .number(let t) = v { return Int(t) }; return nil }
private func faberJSONDouble(_ v: FaberJSONValue) -> Double? { if case .number(let t) = v { return Double(t) }; return nil }
private func faberJSONBool(_ v: FaberJSONValue) -> Bool? { if case .bool(let b) = v { return b }; return nil }
private func faberJSONText(_ v: FaberJSONValue) -> String? { if case .string(let s) = v { return s }; return nil }
private func faberJSONList<T>(_ v: FaberJSONValue, _ f: (FaberJSONValue) -> T?) -> [T]? {
    guard case .array(let items) = v else { return nil }
    var out: [T] = []
    for item in items {
        guard let x = f(item) else { return nil }
        out.append(x)
    }
    return out
}
private func faberJSONOption<T>(_ v: FaberJSONValue, _ f: (FaberJSONValue) -> T?) -> T?? {
    if case .null = v { return .some(nil) }
    guard let x = f(v) else { return nil }
    return .some(x)
}
private func faberJSONMember(_ members: [(String, FaberJSONValue)], _ key: String) -> FaberJSONValue? {
    members.first(where: { $0.0 == key })?.1
}
"#;

/// The helper functions for every requested genus, to follow the module body.
/// Writing one can request another (a nested genus); the queue drains.
pub(crate) fn write_helpers(codegen: &SwiftCodegen<'_>) -> String {
    let mut writer = CodeWriter::new();
    let mut index = 0;
    loop {
        let def_id = {
            let requested = codegen.json_genus_requested.borrow();
            let Some(def_id) = requested.get(index) else {
                break;
            };
            *def_id
        };
        index += 1;
        if index == 1 {
            for line in SUPPORT.lines() {
                writer.writeln(line);
            }
        }
        write_genus_helpers(codegen, def_id, &mut writer);
    }
    writer.finish()
}

fn write_genus_helpers(codegen: &SwiftCodegen<'_>, def_id: DefId, writer: &mut CodeWriter) {
    let Some(shape) = codegen.json_genus_shape(def_id) else {
        return;
    };
    let suffix = helper_suffix(shape);
    let type_name = &shape.type_name;
    let kinds: Vec<Kind> = shape
        .fields
        .iter()
        .filter_map(|field| kind_of(codegen, field.ty, &mut Vec::new()))
        .collect();
    // Requested only after `genus_supported`, so every field has a kind.
    debug_assert_eq!(kinds.len(), shape.fields.len());

    writer.writeln(&format!(
        "private func faberJSONMembers_{suffix}(_ v: {type_name}) -> [(String, FaberJSONValue)] {{"
    ));
    writer.indented(|writer| {
        if shape.fields.is_empty() {
            writer.writeln("return []");
            return;
        }
        writer.writeln("return [");
        writer.indented(|writer| {
            for (field, kind) in shape.fields.iter().zip(&kinds) {
                let value = format!("v.{}", field.ident);
                let kind = if field.sponte {
                    Kind::Option(Box::new(kind.clone()))
                } else {
                    kind.clone()
                };
                writer.writeln(&format!(
                    "({}, {}),",
                    escape_swift_string(&field.key),
                    encode_expr(codegen, &kind, &value)
                ));
            }
        });
        writer.writeln("]");
    });
    writer.writeln("}");

    writer.writeln(&format!(
        "private func faberJSONDecode_{suffix}(_ j: FaberJSONValue) -> {type_name}? {{"
    ));
    writer.indented(|writer| {
        writer.writeln("guard case .object(let m) = j else { return nil }");
        for (index, (field, kind)) in shape.fields.iter().zip(&kinds).enumerate() {
            let key = escape_swift_string(&field.key);
            let optional = field.sponte || matches!(kind, Kind::Option(_));
            if optional {
                let slot = if field.sponte {
                    Kind::Option(Box::new(kind.clone()))
                } else {
                    kind.clone()
                };
                writer.writeln(&format!("let f{index}: {}", slot_swift_type(codegen, field)));
                writer.writeln(&format!("if let raw = faberJSONMember(m, {key}) {{"));
                writer.indented(|writer| {
                    writer.writeln(&format!(
                        "guard let d = {} else {{ return nil }}",
                        decode_expr(codegen, &slot, "raw")
                    ));
                    writer.writeln(&format!("f{index} = d"));
                });
                writer.writeln(&format!("}} else {{ f{index} = nil }}"));
            } else {
                writer.writeln(&format!(
                    "guard let raw{index} = faberJSONMember(m, {key}), let f{index} = {} else {{ return nil }}",
                    decode_expr(codegen, kind, &format!("raw{index}"))
                ));
            }
        }
        let args: Vec<String> = shape
            .fields
            .iter()
            .enumerate()
            .map(|(index, field)| format!("{}: f{index}", field.ident))
            .collect();
        writer.writeln(&format!("return {type_name}({})", args.join(", ")));
    });
    writer.writeln("}");
}

/// The Swift spelling of a field's slot type, for the local holding a decoded
/// optional member.
fn slot_swift_type(codegen: &SwiftCodegen<'_>, field: &JsonField) -> String {
    let base = crate::types::type_to_swift(codegen, field.ty).unwrap_or_else(|_| "Any".to_owned());
    if field.sponte {
        format!("{base}?")
    } else {
        base
    }
}
